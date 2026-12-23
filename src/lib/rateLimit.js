// Per-IP sliding window, in memory (per server instance, resets on restart)
const hits = new Map()
export function allow(request, bucket, limit = 60, windowMs = 3600000) {
  const ip = (request.headers.get('x-forwarded-for') || 'local').split(',')[0].trim()
  const key = bucket + ':' + ip, now = Date.now()
  const recent = (hits.get(key) || []).filter(t => now - t < windowMs)
  const ok = recent.length < limit
  if (ok) recent.push(now)
  hits.set(key, recent)
  return ok
}
