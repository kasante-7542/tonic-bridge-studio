// Regenerate src/api/schema.d.ts from the API's OpenAPI schema (npm run gen:api). Works in any shell.
import { execSync } from 'node:child_process'
import { rmSync, writeFileSync } from 'node:fs'

const spec = execSync('uv run python -m tonicbridge.main', { cwd: '../api', encoding: 'utf8', maxBuffer: 64 << 20 })
writeFileSync('openapi.json', spec)
try {
  execSync('npx -y openapi-typescript@7.13.0 openapi.json -o src/api/schema.d.ts', { stdio: 'inherit' })
} finally {
  rmSync('openapi.json', { force: true })
}
