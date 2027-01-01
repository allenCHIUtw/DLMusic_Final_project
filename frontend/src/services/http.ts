/** Shared API error handling, including FastAPI's structured detail object. */
export async function requireSuccess(response: Response): Promise<Response> {
  if (response.ok) return response;
  let message = `服務錯誤 (${response.status})`;
  try {
    const { detail } = await response.json();
    if (typeof detail === 'string') message = detail;
    else if (typeof detail?.message === 'string') message = detail.message;
  } catch { /* Keep the HTTP diagnostic for non-JSON failures. */ }
  throw new Error(message);
}
