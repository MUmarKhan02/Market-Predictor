import './globals.css'

export const metadata = {
  title: 'Market Predictor',
  description: 'Walk-forward tested stock and crypto forecasts',
}

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body style={{ margin: 0, padding: 0 }}>
        {children}
      </body>
    </html>
  )
}
