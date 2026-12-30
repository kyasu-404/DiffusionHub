let csrf = "local";
export function sessionToken(value: string | null) {
  csrf = value ?? "local";
}
export function lock() {
  window.dispatchEvent(new Event("dh-lock"));
}
export async function api(path: string, options: RequestInit = {}) {
  const headers = new Headers(options.headers);
  if (options.method && options.method !== "GET")
    headers.set("X-DH-CSRF", path === "/api/auth/login" ? "login" : csrf);
  const response = await fetch(path, { ...options, headers });
  if (response.status === 401 && path !== "/api/auth/login") lock();
  return response;
}
