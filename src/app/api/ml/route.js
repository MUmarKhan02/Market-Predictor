import { NextResponse } from 'next/server'
import { allow } from '../../../lib/rateLimit'

const q_limit = 60

export async function GET(request) {
  const q = new URL(request.url).searchParams
  const path = ['predict', 'search', 'volatility'].includes(q.get('path')) ? q.get('path') : 'asset'
  // typing makes many search calls, so they get their own allowance
  const ok = path === 'search' ? allow(request, 'search', 600) : path === 'volatility' ? allow(request, 'vol', 120) : allow(request, 'ml', q_limit)
  if (!ok) return NextResponse.json({ error: 'Rate limit reached. Try again later.' }, { status: 429 })
  q.delete('path')
  try {
    const r = await fetch(`${process.env.ML_URL || 'http://127.0.0.1:8000'}/${path}?${q}`, { cache: 'no-store' })
    return NextResponse.json(await r.json(), { status: r.status })
  } catch {
    return NextResponse.json({ error: 'ML service is not running' }, { status: 502 })
  }
}