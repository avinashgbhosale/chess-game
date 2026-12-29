async function request(path, body) {
  const response = await fetch(`/api${path}`, {
    method: body === undefined ? 'GET' : 'POST',
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  const data = await response.json().catch(() => null)
  if (!response.ok) {
    const detail = typeof data?.detail === 'string' ? data.detail : 'Something went wrong. Try again.'
    const error = new Error(detail)
    error.status = response.status
    throw error
  }
  return data
}

export const getOptions = () => request('/options')
export const createGame = (settings) => request('/games', settings)
export const getGame = (id) => request(`/games/${id}`)
export const makeMove = (id, from, to, promotion) =>
  request(`/games/${id}/move`, { from_square: from, to_square: to, promotion: promotion ?? null })
export const computerMove = (id) => request(`/games/${id}/computer-move`, {})
export const undoMove = (id) => request(`/games/${id}/undo`, {})
export const resignGame = (id) => request(`/games/${id}/resign`, {})
