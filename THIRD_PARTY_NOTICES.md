# Third-Party Software Notices

This document lists verified third-party runtime and development dependencies resolved in `backend/uv.lock` and inspected from installed package metadata in `backend/.venv/Lib/site-packages/*.dist-info/`.

> **Note:** No copyleft (`GPL`/`AGPL`) Python dependencies remain in `backend/pyproject.toml` or `backend/uv.lock` following the Phase 4 migration from `pymupdf` (`1.28.2`, AGPL-3.0/Commercial) to `pypdf` (`7.4.2`, BSD-3-Clause).

## 1. Direct Backend Runtime Dependencies (`backend/pyproject.toml`)

| Package | Version | License (SPDX / Metadata) | Copyright / Attribution Summary | Authoritative Source | Distribution Implications |
| --- | --- | --- | --- | --- | --- |
| `fastapi` | `0.162.0` | MIT | Copyright (c) 2018 Sebastián Ramírez | `fastapi-0.162.0.dist-info/licenses/LICENSE` | Permissive; retain copyright and MIT permission notice. |
| `pydantic` | `2.14.2` | MIT | Copyright (c) 2022 Samuel Colvin | `pydantic-2.14.2.dist-info/licenses/LICENSE` | Permissive; retain copyright and MIT permission notice. |
| `pydantic-settings` | `2.16.2` | MIT | Copyright (c) 2022 Samuel Colvin and other contributors | `pydantic_settings-2.16.2.dist-info/licenses/LICENSE` | Permissive; retain copyright and MIT permission notice. |
| `qdrant-client` | `1.20.0` | Apache-2.0 | Apache License, Version 2.0 (Qdrant) | `qdrant_client-1.20.0.dist-info/licenses/LICENSE` | Permissive with patent grant and `NOTICE`/license retention. |
| `uvicorn` | `0.54.0` | BSD-3-Clause | Copyright © 2017-present, Encode OSS Ltd. | `uvicorn-0.54.0.dist-info/licenses/LICENSE.md` | Permissive; retain copyright, conditions, and disclaimer. |
| `pypdf` | `7.4.2` | BSD-3-Clause | Copyright (c) 2006-2008, Mathieu Fenniak; contributions copyright (c) 2007 Ashish Kulkarni, 2014 Steve Witham | `pypdf-7.4.2.dist-info/licenses/LICENSE` | Permissive; retain copyright, disclaimer, and non-endorsement clause. |
| `python-multipart` | `0.0.33` | Apache-2.0 | Apache License, Version 2.0 | `python_multipart-0.0.33.dist-info/licenses/LICENSE.txt` | Permissive; retain Apache-2.0 notice. |
| `tiktoken` | `0.14.0` | MIT | Copyright (c) 2022 OpenAI, Shantanu Jain | `tiktoken-0.14.0.dist-info/licenses/LICENSE` | Permissive; retain copyright and MIT notice. Note: downloads/caches `cl100k_base` BPE rank file on first cold run if uncached. |
| `google-genai` | `3.7.0` | Apache-2.0 | Apache License, Version 2.0 (Google LLC) | `google_genai-3.7.0.dist-info/licenses/LICENSE` | Permissive SDK; runtime API usage governed separately by Google Gemini API Terms of Service. |

## 2. Transitive Backend Runtime Dependencies (`backend/uv.lock`)

| Package | Version | License | Attribution / Source | Implications |
| --- | --- | --- | --- | --- |
| `annotated-doc` | `0.0.5` | MIT | Copyright (c) 2025 Sebastián Ramírez (`annotated_doc-0.0.5.dist-info/licenses/LICENSE`) | Permissive |
| `annotated-types` | `0.8.0` | MIT | Copyright (c) 2022 the contributors (`annotated_types-0.8.0.dist-info/licenses/LICENSE`) | Permissive |
| `anyio` | `4.15.1` | MIT | Copyright (c) 2018 Alex Grönholm (`anyio-4.15.1.dist-info/licenses/LICENSE`) | Permissive |
| `certifi` | `2026.10.23` | MPL-2.0 | Mozilla Public License 2.0 (`certifi-2026.10.23.dist-info/licenses/LICENSE`) | File-level weak copyleft; unmodified inclusion is compatible with proprietary/commercial distribution. |
| `cffi` | `2.1.1` | MIT-0 | MIT No Attribution (`cffi-2.1.1.dist-info/licenses/LICENSE`) | Permissive |
| `charset-normalizer` | `3.5.2` | MIT | Copyright (c) 2025 TAHRI Ahmed R. (`charset_normalizer-3.5.2.dist-info/licenses/LICENSE`) | Permissive |
| `click` | `8.5.0` | BSD-3-Clause | Copyright 2014 Pallets (`click-8.5.0.dist-info/licenses/LICENSE.txt`) | Permissive |
| `colorama` | `0.4.6` | BSD-3-Clause | Copyright (c) 2010 Jonathan Hartley (`colorama-0.4.6.dist-info/licenses/LICENSE.txt`) | Permissive |
| `cryptography` | `51.0.1` | Apache-2.0 OR BSD-3-Clause | Dual-licensed (`cryptography-51.0.1.dist-info/licenses/LICENSE`) | Permissive (either option) |
| `distro` | `1.9.0` | Apache-2.0 | Apache License 2.0 (`distro-1.9.0.dist-info/LICENSE`) | Permissive |
| `google-auth` | `2.63.3` | Apache-2.0 | Apache License 2.0 (`google_auth-2.63.3.dist-info/licenses/LICENSE`) | Permissive |
| `grpcio` | `1.85.1` | Apache-2.0 | Apache License 2.0 (`grpcio-1.85.1.dist-info/licenses/LICENSE`) | Permissive |
| `h11` | `0.16.0` | MIT | Copyright (c) 2016 Nathaniel J. Smith (`h11-0.16.0.dist-info/licenses/LICENSE.txt`) | Permissive |
| `h2` | `4.4.1` | MIT | Copyright (c) 2015-2020 Cory Benfield (`h2-4.4.1.dist-info/licenses/LICENSE`) | Permissive |
| `hpack` | `4.2.0` | MIT | Copyright (c) 2014 Cory Benfield (`hpack-4.2.0.dist-info/licenses/LICENSE`) | Permissive |
| `httpcore` | `1.0.9` | BSD-3-Clause | Copyright © 2020 Encode OSS Ltd. (`httpcore-1.0.9.dist-info/licenses/LICENSE.md`) | Permissive |
| `httpx` | `0.28.1` | BSD-3-Clause | Copyright © 2019 Encode OSS Ltd. (`httpx-0.28.1.dist-info/licenses/LICENSE.md`) | Permissive |
| `hyperframe` | `6.1.0` | MIT | Copyright (c) 2014 Cory Benfield (`hyperframe-6.1.0.dist-info/LICENSE`) | Permissive |
| `idna` | `3.20` | BSD-3-Clause | Copyright (c) 2013-2026 Kim Davies (`idna-3.20.dist-info/licenses/LICENSE.md`) | Permissive |
| `numpy` | `2.5.4` | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | NumPy Developers (`numpy-2.5.4.dist-info/licenses/LICENSE.txt`) | Permissive; retain included notices if bundled. |
| `opentelemetry-api` | `1.45.2` | Apache-2.0 | Apache License 2.0 (`opentelemetry_api-1.45.2.dist-info/licenses/LICENSE`) | Permissive |
| `packaging` | `26.3` | Apache-2.0 OR BSD-2-Clause | Dual-licensed (`packaging-26.3.dist-info/licenses/LICENSE`) | Permissive |
| `portalocker` | `4.4.2` | BSD-3-Clause | Portalocker (`portalocker-4.4.2.dist-info/licenses/LICENSE`) | Permissive |
| `protobuf` | `7.36.2` | BSD-3-Clause | Google Inc. (`protobuf-7.36.2.dist-info/LICENSE`) | Permissive |
| `pyasn1` | `0.6.5` | BSD-2-Clause | `pyasn1-0.6.5.dist-info/licenses/LICENSE.rst` | Permissive |
| `pyasn1-modules` | `0.4.2` | BSD | `pyasn1_modules-0.4.2.dist-info/licenses/LICENSE.txt` | Permissive |
| `pycparser` | `3.12` | BSD-3-Clause | `pycparser-3.12.dist-info/licenses/LICENSE` | Permissive |
| `pydantic-core` | `2.50.2` | MIT | Copyright (c) 2022 Samuel Colvin (`pydantic_core-2.50.2.dist-info/licenses/LICENSE`) | Permissive |
| `python-dotenv` | `1.2.4` | BSD-3-Clause | Copyright (c) 2014 Saurabh Kumar (`python_dotenv-1.2.4.dist-info/licenses/LICENSE`) | Permissive |
| `regex` | `2026.9.29` | Apache-2.0 AND CNRI-Python | Secret Labs AB / Apache-2.0 (`regex-2026.9.29.dist-info/licenses/LICENSE.txt`) | Permissive |
| `requests` | `2.34.2` | Apache-2.0 | Apache License 2.0 (`requests-2.34.2.dist-info/licenses/LICENSE`) | Permissive |
| `sniffio` | `1.3.1` | MIT OR Apache-2.0 | Dual-licensed (`sniffio-1.3.1.dist-info/LICENSE`) | Permissive |
| `starlette` | `1.10.0` | BSD-3-Clause | Copyright © 2018 Encode OSS Ltd. (`starlette-1.10.0.dist-info/licenses/LICENSE.md`) | Permissive |
| `tenacity` | `9.1.4` | Apache-2.0 | Apache License 2.0 (`tenacity-9.1.4.dist-info/licenses/LICENSE`) | Permissive |
| `truststore` | `0.10.5` | MIT | Copyright (c) 2022 Seth Michael Larson (`truststore-0.10.5.dist-info/licenses/LICENSE`) | Permissive |
| `typing-extensions` | `4.16.0` | PSF-2.0 | Python Software Foundation (`typing_extensions-4.16.0.dist-info/licenses/LICENSE`) | Permissive |
| `typing-inspection` | `0.4.4` | MIT | Copyright (c) Pydantic Services Inc. 2025 to present (`typing_inspection-0.4.4.dist-info/licenses/LICENSE`) | Permissive |
| `urllib3` | `2.8.0` | MIT | Copyright (c) 2008-2020 Andrey Petrov (`urllib3-2.8.0.dist-info/licenses/LICENSE.txt`) | Permissive |
| `websockets` | `17.4` | BSD-3-Clause | Copyright (c) Aymeric Augustin (`websockets-17.4.dist-info/licenses/LICENSE`) | Permissive |

## 3. Development-Only Dependencies (`backend/pyproject.toml` `[dependency-groups]`)

Not required at runtime in a client-only Agent Skill distribution:
- `httpx2==2.16.0` (BSD-3-Clause) + `httpcore2==2.16.0` (BSD-3-Clause)
- `pytest==9.2.0` (MIT), `iniconfig==2.3.1` (MIT), `pluggy==1.7.0` (MIT), `Pygments==2.21.0` (BSD-2-Clause)
- `ruff==0.17.4` (MIT)

## 4. Client-Only Agent Skill (`agent-skill/scripts/`)

- `aristos_client.py` and `aristos_ask.py` use **Python standard library modules only** and bundle **zero** third-party libraries.

## 5. External Runtime Services & Terms

- **Qdrant (`qdrant/qdrant:v1.20.0`):** Run separately by the user via Docker Compose (`docker-compose.yml`); Qdrant itself is Apache-2.0, while container base OS packages carry their respective distro notices if redistributed.
- **Google Gemini Developer API:** Accessed over HTTPS at runtime using the user's `GEMINI_API_KEY`; usage is governed by Google's Gemini API Terms of Service (free-tier vs. paid billing data-retention terms).
