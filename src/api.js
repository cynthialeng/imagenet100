export async function readJSON(response) {
  let data
  try { data = await response.json() } catch {
    throw new Error('The API did not respond. Check the backend on port 8000.')
  }
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'The request failed. Please try again.')
  return data
}

export const percent = (value) => `${(value * 100).toFixed(1)}%`
