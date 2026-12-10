import { createClient } from 'https://esm.sh/@supabase/supabase-js@2';

const corsHeaders = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Headers': 'authorization, x-client-info, apikey, content-type',
  'Access-Control-Allow-Methods': 'POST, OPTIONS',
};

interface DeleteModelRequestBody {
  modelId?: string;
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

Deno.serve(async (req: Request) => {
  if (req.method === 'OPTIONS') {
    return new Response('ok', { headers: corsHeaders });
  }

  try {
    const supabaseUrl = Deno.env.get('SUPABASE_URL') ?? '';
    const supabaseKey =
      Deno.env.get('SUPABASE_SERVICE_ROLE_KEY') ?? Deno.env.get('SUPABASE_ANON_KEY') ?? '';

    if (!supabaseUrl || !supabaseKey) {
      return new Response(
        JSON.stringify({ error: 'Konfigurasi SUPABASE_URL atau key tidak tersedia.' }),
        { status: 500, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
      );
    }

    const authHeader = req.headers.get('Authorization') ?? `Bearer ${supabaseKey}`;
    const supabase = createClient(supabaseUrl, supabaseKey, {
      global: { headers: { Authorization: authHeader } },
      auth: { persistSession: false, autoRefreshToken: false },
    });

    const body = (await req.json()) as DeleteModelRequestBody;
    const modelId = body.modelId?.trim();

    if (!modelId) {
      return new Response(
        JSON.stringify({ error: 'Parameter modelId wajib diisi.' }),
        { status: 400, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
      );
    }

    // 1. Inspect single model dependencies & Storage paths
    const { data: depInfo, error: depErr } = await supabase.rpc(
      'inspect_model_dependencies',
      { p_model_id: modelId }
    );

    if (depErr) {
      return new Response(
        JSON.stringify({ error: depErr.message }),
        { status: 400, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
      );
    }

    if (!depInfo?.model_exists) {
      return new Response(
        JSON.stringify({ error: 'Model atau riwayat training tidak ditemukan di Supabase.' }),
        { status: 404, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
      );
    }

    // 2. Delete ONLY this model's artifacts from absa-models Storage BEFORE touching DB
    const artifactPaths = new Set<string>();
    const rawFiles = Array.isArray(depInfo.model_storage_files)
      ? (depInfo.model_storage_files as Array<{ bucket: string; path: string }>)
      : [];

    for (const f of rawFiles) {
      if (f.path) artifactPaths.add(f.path);
    }

    const datasetPrefix = depInfo.dataset_id ? String(depInfo.dataset_id) : 'local';
    await listFolderRecursively(
      supabase,
      'absa-models',
      `${datasetPrefix}/${modelId}`,
      artifactPaths
    );
    await listFolderRecursively(
      supabase,
      'absa-models',
      `local/${modelId}`,
      artifactPaths
    );

    let removedStorageCount = 0;
    const paths = Array.from(artifactPaths);
    if (paths.length > 0) {
      const { error: rmErr } = await supabase.storage.from('absa-models').remove(paths);
      if (rmErr && !/not found/i.test(rmErr.message)) {
        return new Response(
          JSON.stringify({
            error: `Gagal menghapus file model dari Supabase Storage: ${rmErr.message}. Metadata model tidak dihapus.`,
          }),
          { status: 500, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
        );
      }
      removedStorageCount = paths.length;
    }

    // 3. Delete single model & orphaned session/config cleanly without touching parent dataset
    const { data: result, error: delErr } = await supabase.rpc('delete_model_safely', {
      p_model_id: modelId,
    });

    if (delErr) {
      return new Response(
        JSON.stringify({ error: delErr.message }),
        { status: 400, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
      );
    }

    return new Response(
      JSON.stringify({
        success: true,
        removedStorageCount,
        ...result,
      }),
      { status: 200, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
    );
  } catch (err) {
    return new Response(
      JSON.stringify({
        error: err instanceof Error ? err.message : 'Kesalahan internal penghapusan model.',
      }),
      { status: 500, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
    );
  }
});
