import { createClient } from 'https://esm.sh/@supabase/supabase-js@2';

const corsHeaders = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Headers': 'authorization, x-client-info, apikey, content-type',
  'Access-Control-Allow-Methods': 'POST, OPTIONS',
};

const UUID_REGEX = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

interface DeleteRequestBody {
  datasetId?: string;
  confirmWithModels?: boolean;
}

async function listFolderRecursively(
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  supabase: any,
  bucket: string,
  prefix: string,
  collected: Set<string>
): Promise<void> {
  if (!prefix) return;
  const { data: items, error } = await supabase.storage
    .from(bucket)
    .list(prefix, { limit: 1000 });
  if (error || !Array.isArray(items)) return;

  for (const item of items) {
    if (!item?.name) continue;
    const fullPath = `${prefix}/${item.name}`;
    if (item.id === null) {
      await listFolderRecursively(supabase, bucket, fullPath, collected);
    } else {
      collected.add(fullPath);
    }
  }
}

async function removeStoragePathsChunked(
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  supabase: any,
  bucket: string,
  paths: string[]
): Promise<number> {
  let removed = 0;
  const chunkSize = 100;
  for (let i = 0; i < paths.length; i += chunkSize) {
    const chunk = paths.slice(i, i + chunkSize);
    let lastError: string | null = null;
    for (let attempt = 0; attempt < 3; attempt++) {
      if (attempt > 0) {
        await new Promise((r) => setTimeout(r, 350 * Math.pow(2, attempt - 1)));
      }
      const { error: rmErr } = await supabase.storage.from(bucket).remove(chunk);
      if (!rmErr || /not found/i.test(rmErr.message)) {
        lastError = null;
        break;
      }
      lastError = rmErr.message;
    }
    if (lastError) {
      throw new Error(`Bucket ${bucket}: ${lastError}`);
    }
    removed += chunk.length;
  }
  return removed;
}

Deno.serve(async (req: Request) => {
  if (req.method === 'OPTIONS') {
    return new Response('ok', { headers: corsHeaders });
  }

  if (req.method !== 'POST') {
    return new Response(
      JSON.stringify({ error: 'Metode harus POST.', failedStage: 'validation', retryable: false }),
      { status: 405, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
    );
  }

  try {
    const supabaseUrl = Deno.env.get('SUPABASE_URL') ?? '';
    const supabaseKey =
      Deno.env.get('SUPABASE_SERVICE_ROLE_KEY') ?? Deno.env.get('SUPABASE_ANON_KEY') ?? '';

    if (!supabaseUrl || !supabaseKey) {
      return new Response(
        JSON.stringify({
          error: 'Konfigurasi SUPABASE_URL atau key tidak tersedia.',
          failedStage: 'config',
          retryable: false,
        }),
        { status: 500, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
      );
    }

    const authHeader = req.headers.get('Authorization') ?? `Bearer ${supabaseKey}`;
    const supabase = createClient(supabaseUrl, supabaseKey, {
      global: { headers: { Authorization: authHeader } },
      auth: { persistSession: false, autoRefreshToken: false },
    });

    const body = (await req.json()) as DeleteRequestBody;
    const datasetId = body.datasetId?.trim() ?? '';
    const confirmWithModels = Boolean(body.confirmWithModels);

    if (!datasetId || !UUID_REGEX.test(datasetId)) {
      return new Response(
        JSON.stringify({
          error: 'Parameter datasetId harus berupa UUID yang valid.',
          failedStage: 'validation',
          retryable: false,
        }),
        { status: 400, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
      );
    }

    // 1. Inspect ALL dependencies across 10 tables & Storage
    const { data: depInfo, error: depErr } = await supabase.rpc(
      'inspect_dataset_dependencies',
      { p_dataset_id: datasetId }
    );

    if (depErr) {
      return new Response(
        JSON.stringify({
          error: depErr.message,
          failedStage: 'inspection',
          retryable: true,
        }),
        { status: 400, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
      );
    }

    if (!depInfo?.dataset_exists) {
      return new Response(
        JSON.stringify({
          error: 'Dataset tidak ditemukan di Supabase.',
          failedStage: 'inspection',
          retryable: false,
        }),
        { status: 404, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
      );
    }

    const modelsCount = Number(depInfo.models_count ?? 0);
    const sessionsCount = Number(depInfo.sessions_count ?? 0);
    const configsCount = Number(depInfo.configs_count ?? 0);

    if ((modelsCount > 0 || sessionsCount > 0 || configsCount > 0) && !confirmWithModels) {
      return new Response(
        JSON.stringify({
          error: `Dataset memiliki ${modelsCount} model dan ${sessionsCount} sesi training terkait yang akan ikut terhapus.`,
          code: 'DATASET_IN_USE',
          failedStage: 'confirmation',
          retryable: false,
          dependencies: depInfo,
        }),
        { status: 409, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
      );
    }

    // 2. Collect physical CSV files (absa-datasets) AND model/tokenizer/vocab artifact files (absa-models)
    const bucketGroups = new Map<string, Set<string>>();
    const addPath = (bucket: string, path?: string | null) => {
      if (!path) return;
      if (!bucketGroups.has(bucket)) bucketGroups.set(bucket, new Set());
      bucketGroups.get(bucket)!.add(path);
    };

    const storageFiles = Array.isArray(depInfo.storage_files)
      ? (depInfo.storage_files as Array<{ bucket: string; path: string }>)
      : [];
    for (const f of storageFiles) {
      addPath(f.bucket || 'absa-datasets', f.path);
    }

    const modelStorageFiles = Array.isArray(depInfo.model_storage_files)
      ? (depInfo.model_storage_files as Array<{ bucket: string; path: string }>)
      : [];
    for (const mf of modelStorageFiles) {
      addPath(mf.bucket || 'absa-models', mf.path);
    }

    const prefixCandidates = Array.from(
      new Set([depInfo.dataset_id, depInfo.legacy_id, datasetId].filter(Boolean) as string[])
    );

    const csvPrefixPaths = new Set<string>();
    const modelPrefixPaths = new Set<string>();

    for (const prefix of prefixCandidates) {
      await listFolderRecursively(supabase, 'absa-datasets', prefix, csvPrefixPaths);
      await listFolderRecursively(supabase, 'absa-models', prefix, modelPrefixPaths);
    }

    const affectedModels = Array.isArray(depInfo.affected_models)
      ? (depInfo.affected_models as Array<{ id: string }>)
      : [];
    for (const am of affectedModels) {
      if (!am?.id) continue;
      for (const prefix of [...prefixCandidates, 'local']) {
        await listFolderRecursively(supabase, 'absa-models', `${prefix}/${am.id}`, modelPrefixPaths);
      }
    }

    for (const p of csvPrefixPaths) addPath('absa-datasets', p);
    for (const p of modelPrefixPaths) addPath('absa-models', p);

    const targetPathsList: string[] = [];
    for (const [b, set] of bucketGroups.entries()) {
      for (const p of set) targetPathsList.push(`${b}/${p}`);
    }

    // Record deletion coordination log (safe best-effort if table exists)
    let logId: string | null = null;
    try {
      const { data: prevLog } = await supabase
        .from('dataset_deletion_logs')
        .select('id, retry_count')
        .eq('dataset_id', depInfo.dataset_id)
        .in('status', ['started', 'storage_cleaned', 'failed'])
        .order('created_at', { ascending: false })
        .limit(1)
        .maybeSingle();

      if (prevLog?.id) {
        logId = String(prevLog.id);
        await supabase
          .from('dataset_deletion_logs')
          .update({
            status: 'started',
            failed_stage: null,
            error_message: null,
            storage_paths_target: targetPathsList,
            retry_count: Number(prevLog.retry_count ?? 0) + 1,
            updated_at: new Date().toISOString(),
          })
          .eq('id', logId);
      } else {
        const { data: insLog } = await supabase
          .from('dataset_deletion_logs')
          .insert({
            dataset_id: depInfo.dataset_id,
            file_name: String(depInfo.file_name || ''),
            status: 'started',
            storage_paths_target: targetPathsList,
          })
          .select('id')
          .single();
        if (insLog?.id) logId = String(insLog.id);
      }
    } catch {
      // Ignore if dataset_deletion_logs is not yet migrated
    }

    // 3. Delete ALL Storage objects BEFORE touching database metadata; abort on failure for safe retry
    let removedStorageCount = 0;
    try {
      for (const [bucket, pathSet] of bucketGroups.entries()) {
        const paths = Array.from(pathSet);
        if (paths.length === 0) continue;
        removedStorageCount += await removeStoragePathsChunked(supabase, bucket, paths);
      }
    } catch (storageErr) {
      const msg =
        storageErr instanceof Error ? storageErr.message : 'Gagal menghapus file dari Supabase Storage.';
      if (logId) {
        await supabase
          .from('dataset_deletion_logs')
          .update({
            status: 'failed',
            failed_stage: 'storage',
            error_message: msg,
            storage_paths_removed: removedStorageCount,
            updated_at: new Date().toISOString(),
          })
          .eq('id', logId);
      }
      return new Response(
        JSON.stringify({
          error: `${msg}. Metadata database belum dihapus agar tetap konsisten dan dapat di-retry.`,
          failedStage: 'storage',
          retryable: true,
        }),
        { status: 500, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
      );
    }

    if (logId) {
      await supabase
        .from('dataset_deletion_logs')
        .update({
          status: 'storage_cleaned',
          storage_paths_removed: removedStorageCount,
          updated_at: new Date().toISOString(),
        })
        .eq('id', logId);
    }

    // 4. Execute centralized atomic PostgreSQL transaction across all 10 tables
    let delRes = await supabase.rpc('delete_dataset_completely', {
      p_dataset_id: depInfo.dataset_id,
      p_confirm_with_models: confirmWithModels,
    });

    if (delRes.error && delRes.error.code === 'PGRST202') {
      delRes = await supabase.rpc('delete_dataset_safely', {
        p_dataset_id: depInfo.dataset_id,
        p_confirm_with_models: confirmWithModels,
      });
    }

    if (delRes.error) {
      if (logId) {
        await supabase
          .from('dataset_deletion_logs')
          .update({
            status: 'failed',
            failed_stage: 'database',
            error_message: delRes.error.message,
            updated_at: new Date().toISOString(),
          })
          .eq('id', logId);
      }
      return new Response(
        JSON.stringify({
          error: delRes.error.message,
          failedStage: 'database',
          retryable: true,
        }),
        { status: 500, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
      );
    }

    if (logId) {
      await supabase
        .from('dataset_deletion_logs')
        .update({
          status: 'completed',
          failed_stage: null,
          error_message: null,
          deleted_counts: delRes.data?.deleted_counts ?? {},
          updated_at: new Date().toISOString(),
        })
        .eq('id', logId);
    }

    return new Response(
      JSON.stringify({
        success: true,
        removedStorageCount,
        ...(delRes.data ?? {}),
      }),
      { status: 200, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
    );
  } catch (err) {
    return new Response(
      JSON.stringify({
        error: err instanceof Error ? err.message : 'Kesalahan internal penghapusan dataset.',
        failedStage: 'unknown',
        retryable: true,
      }),
      { status: 500, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
    );
  }
});
