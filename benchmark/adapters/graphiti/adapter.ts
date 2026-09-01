/**
 * Graphiti adapter (#17) — Zep's open-source temporal-knowledge-graph core
 * (getzep/graphiti, Apache 2.0). The closest local proxy to Zep's published
 * LongMemEval numbers without the cloud. Needs a Neo4j service (see
 * docker-compose.yml `neo4j`). Gated: fails clearly if python/graphiti/Neo4j
 * are absent.
 */
import * as path from 'path'
import { fileURLToPath } from 'url'
import { pythonMemorySystem } from '../subprocess.js'

const __dirname = path.dirname(fileURLToPath(import.meta.url))

export const makeGraphitiAdapter = () =>
  pythonMemorySystem({
    name: 'graphiti',
    capabilities: { timestamps: true, roles: true, local: true, deterministic: false, bundledAnswer: false },
    serverPath: path.join(__dirname, 'server.py'),
  })
