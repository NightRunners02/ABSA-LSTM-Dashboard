import { createClient, SupabaseClient } from '@supabase/supabase-js';

const rawUrl = import.meta.env.VITE_SUPABASE_URL as string | undefined;
const rawAnonKey = import.meta.env.VITE_SUPABASE_ANON_KEY as string | undefined;

const normalizedUrl = rawUrl
  ? rawUrl.replace(/\/rest\/v1\/?$/i, '').replace(/\/+$/, '')
  : '';

export const supabaseUrl = normalizedUrl;
export const supabaseAnonKey = rawAnonKey ?? '';
export const isSupabaseConfigured = Boolean(normalizedUrl && rawAnonKey);

export const supabase: SupabaseClient | null = isSupabaseConfigured
  ? createClient(normalizedUrl, rawAnonKey!, {
      auth: {
        persistSession: false,
        autoRefreshToken: false,
      },
    })
  : null;
