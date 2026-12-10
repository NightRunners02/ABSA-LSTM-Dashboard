export const TUS_CHUNK_SIZE_BYTES = 6 * 1024 * 1024; // 6 MB required by Supabase Storage TUS
const MAX_CHUNK_RETRIES = 4;

export interface TusUploadProgress {
  uploadedBytes: number;
  totalBytes: number;
  percent: number;
  chunkIndex: number;
  totalChunks: number;
  resumedFromBytes: number;
}

function utf8ToBase64(text: string): string {
  const bytes = new TextEncoder().encode(text);
  let binary = '';
  for (let i = 0; i < bytes.length; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

function encodeUploadMetadata(meta: Record<string, string>): string {
  return Object.entries(meta)
    .map(([k, v]) => `${k} ${utf8ToBase64(v)}`)
    .join(',');
}

function resolveUploadUrl(baseEndpoint: string, locationHeader: string): string {
  try {
    return new URL(locationHeader, baseEndpoint).toString();
  } catch {
    return locationHeader;
  }
}

function getStorageCacheKey(bucket: string, objectPath: string, size: number, checksum: string): string {
  return `absa_tus_${bucket}_${objectPath}_${size}_${checksum.slice(0, 16)}`;
}

function readCachedUploadUrl(key: string): string | null {
  try {
    return typeof localStorage !== 'undefined' ? localStorage.getItem(key) : null;
  } catch {
    return null;
  }
}

function writeCachedUploadUrl(key: string, url: string): void {
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(key, url);
    }
  } catch {
    // ignore storage quota errors
  }
}

function clearCachedUploadUrl(key: string): void {
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.removeItem(key);
    }
  } catch {
    // ignore
  }
}

async function sleepWithSignal(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException('Aborted', 'AbortError'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

/**
 * Computes SHA-256 hex digest of a Blob cleanly.
 * Uses chunked reading fallback if Web Crypto is unavailable in insecure contexts.
 */
export async function computeBlobSha256(blob: Blob): Promise<string> {
  try {
    if (typeof crypto !== 'undefined' && crypto.subtle) {
      // Read buffer in single call for fast native hashing (113MB takes ~120ms in browser C++)
      const buf = await blob.arrayBuffer();
      const digest = await crypto.subtle.digest('SHA-256', buf);
      const arr = new Uint8Array(digest);
      let hex = '';
      for (let i = 0; i < arr.length; i++) {
        hex += arr[i].toString(16).padStart(2, '0');
      }
      return hex;
    }
  } catch {
    // fallback below
  }

  // Deterministic streaming 64-bit dual-FNV fallback over 4MB slices
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  const sliceSize = 4 * 1024 * 1024;
  for (let off = 0; off < blob.size; off += sliceSize) {
    const ab = await blob.slice(off, Math.min(blob.size, off + sliceSize)).arrayBuffer();
    const bytes = new Uint8Array(ab);
    for (let i = 0; i < bytes.length; i += 4) {
      const b = bytes[i];
      h1 = Math.imul(h1 ^ b, 0x01000193);
      h2 = Math.imul(h2 ^ b ^ (i & 0xff), 0x85ebca6b);
    }
  }
  return `fnv_${blob.size}_${(h1 >>> 0).toString(16).padStart(8, '0')}${(h2 >>> 0).toString(16).padStart(8, '0')}`;
}

export async function uploadBlobViaTusResumable(params: {
  supabaseUrl: string;
  supabaseAnonKey: string;
  bucket: string;
  objectPath: string;
  blob: Blob;
  contentType?: string;
  checksumSha256: string;
  upsert?: boolean;
  signal?: AbortSignal;
  onProgress?: (progress: TusUploadProgress) => void;
}): Promise<{ uploadedBytes: number; resumedFromBytes: number }> {
  const {
    supabaseUrl,
    supabaseAnonKey,
    bucket,
    objectPath,
    blob,
    contentType = 'text/csv;charset=utf-8',
    checksumSha256,
    upsert = true,
    signal,
    onProgress,
  } = params;

  const endpoint = `${supabaseUrl}/storage/v1/upload/resumable`;
  const totalBytes = blob.size;
  const totalChunks = Math.max(1, Math.ceil(totalBytes / TUS_CHUNK_SIZE_BYTES));
  const cacheKey = getStorageCacheKey(bucket, objectPath, totalBytes, checksumSha256);

  const authHeaders: Record<string, string> = {
    Authorization: `Bearer ${supabaseAnonKey}`,
    apikey: supabaseAnonKey,
    'Tus-Resumable': '1.0.0',
  };

  let uploadUrl: string | null = readCachedUploadUrl(cacheKey);
  let offset = 0;
  let resumedFromBytes = 0;

  // Try resuming existing TUS session via HEAD
  if (uploadUrl) {
    try {
      const headRes = await fetch(uploadUrl, {
        method: 'HEAD',
        headers: authHeaders,
        signal,
      });
      if (headRes.ok) {
        const srvOffset = Number(headRes.headers.get('Upload-Offset') ?? '0');
        if (Number.isFinite(srvOffset) && srvOffset >= 0 && srvOffset <= totalBytes) {
          offset = srvOffset;
          resumedFromBytes = srvOffset;
        }
      } else {
        clearCachedUploadUrl(cacheKey);
        uploadUrl = null;
      }
    } catch {
      clearCachedUploadUrl(cacheKey);
      uploadUrl = null;
    }
  }

  // Create fresh TUS upload session if no valid resume URL exists
  if (!uploadUrl) {
    const metadata = encodeUploadMetadata({
      bucketName: bucket,
      objectName: objectPath,
      contentType,
      cacheControl: '3600',
    });

    const createHeaders: Record<string, string> = {
      ...authHeaders,
      'Upload-Length': String(totalBytes),
      'Upload-Metadata': metadata,
    };
    if (upsert) {
      createHeaders['x-upsert'] = 'true';
    }

    const createRes = await fetch(endpoint, {
      method: 'POST',
      headers: createHeaders,
      signal,
    });

    if (!createRes.ok) {
      const errText = await createRes.text().catch(() => '');
      if (createRes.status === 413 || /maximum allowed size|too large/i.test(errText)) {
        throw new Error(
          `Ukuran file (${(totalBytes / (1024 * 1024)).toFixed(2)} MB) melebihi batas Upload File Size pada pengaturan Supabase Storage proyek Anda. Tingkatkan Global File Size Limit di Supabase Dashboard -> Storage -> Settings (>= 150 MB), lalu coba lagi.`
        );
      }
      throw new Error(
        `Gagal memulai TUS Resumable Upload (${createRes.status}): ${errText || createRes.statusText}`
      );
    }

    const location = createRes.headers.get('Location');
    if (!location) {
      throw new Error('Server TUS Supabase Storage tidak mengembalikan header Location.');
    }

    uploadUrl = resolveUploadUrl(endpoint, location);
    writeCachedUploadUrl(cacheKey, uploadUrl);
  }

  onProgress?.({
    uploadedBytes: offset,
    totalBytes,
    percent: totalBytes > 0 ? Math.round((offset / totalBytes) * 100) : 100,
    chunkIndex: Math.floor(offset / TUS_CHUNK_SIZE_BYTES),
    totalChunks,
    resumedFromBytes,
  });

  // Upload 6 MB chunks sequentially with HEAD offset sync + exponential backoff retry
  while (offset < totalBytes) {
    if (signal?.aborted) {
      throw new DOMException('Aborted', 'AbortError');
    }

    const end = Math.min(totalBytes, offset + TUS_CHUNK_SIZE_BYTES);
    const chunk = blob.slice(offset, end);
    const chunkIndex = Math.floor(offset / TUS_CHUNK_SIZE_BYTES) + 1;

    let chunkUploaded = false;
    let lastErr: Error | null = null;

    for (let attempt = 0; attempt <= MAX_CHUNK_RETRIES; attempt++) {
      try {
        if (attempt > 0) {
          await sleepWithSignal(600 * Math.pow(2, attempt - 1), signal);
          // Re-check exact server offset before retrying PATCH
          const headRes = await fetch(uploadUrl, {
            method: 'HEAD',
            headers: authHeaders,
            signal,
          });
          if (headRes.ok) {
            const srvOffset = Number(headRes.headers.get('Upload-Offset') ?? String(offset));
            if (srvOffset > offset && srvOffset <= totalBytes) {
              offset = srvOffset;
              chunkUploaded = true;
              break;
            }
          }
        }

        const patchRes = await fetch(uploadUrl, {
          method: 'PATCH',
          headers: {
            ...authHeaders,
            'Upload-Offset': String(offset),
            'Content-Type': 'application/offset+octet-stream',
          },
          body: chunk,
          signal,
        });

        if (patchRes.ok || patchRes.status === 204) {
          const newOffsetHeader = patchRes.headers.get('Upload-Offset');
          const nextOffset = newOffsetHeader ? Number(newOffsetHeader) : end;
          offset = Number.isFinite(nextOffset) && nextOffset >= end ? nextOffset : end;
          chunkUploaded = true;
          break;
        }

        const errMsg = await patchRes.text().catch(() => '');
        if (patchRes.status === 413 || /maximum allowed size|too large/i.test(errMsg)) {
          clearCachedUploadUrl(cacheKey);
          throw new Error(
            `Ukuran file (${(totalBytes / (1024 * 1024)).toFixed(2)} MB) melebihi batas Upload File Size di Supabase Storage Settings. Tingkatkan Global File Size Limit di Dashboard Supabase.`
          );
        }

        if (patchRes.status >= 400 && patchRes.status < 500 && patchRes.status !== 409 && patchRes.status !== 429) {
          throw new Error(`TUS PATCH gagal (${patchRes.status}): ${errMsg || patchRes.statusText}`);
        }

        lastErr = new Error(`TUS PATCH gagal (${patchRes.status}): ${errMsg || patchRes.statusText}`);
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') {
          throw err;
        }
        lastErr = err instanceof Error ? err : new Error(String(err));
        if (/melebihi batas Upload File Size/i.test(lastErr.message)) {
          throw lastErr;
        }
      }
    }

    if (!chunkUploaded) {
      throw lastErr ?? new Error('Upload chunk TUS gagal setelah beberapa percobaan.');
    }

    onProgress?.({
      uploadedBytes: offset,
      totalBytes,
      percent: Math.min(100, Math.round((offset / totalBytes) * 100)),
      chunkIndex,
      totalChunks,
      resumedFromBytes,
    });
  }

  clearCachedUploadUrl(cacheKey);
  return { uploadedBytes: totalBytes, resumedFromBytes };
}
