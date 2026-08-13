/**
 * Base URL for the backend API. In development, Vite proxies `/api` to the
 * backend (see vite.config.ts), so this stays relative unless overridden.
 */
export const API_BASE_URL: string = import.meta.env.VITE_API_BASE_URL ?? "/api/v1";
