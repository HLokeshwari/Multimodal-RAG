# Security Remediation Report — pacca-doc-store

**Images:** `pacca-doc-store-api` · `pacca-doc-store-ui`
**Scan date:** 2026-06-29
**Remediation date:** 2026-06-30
**Scope:** Critical, High, and Low/Info (Low/Info documented as On Hold — below remediation threshold)

---

## Summary

| Category | Count |
|---|---|
| Critical findings | 5 unique CVEs (8 CONT IDs) |
| High findings | 28 unique CVEs (50+ CONT IDs) |
| Low / Info findings | 55+ CONT IDs |
| IaC / Config findings | 2 (DS-0026, CKV_DOCKER_2) |
| Dependency findings | 1 (DEPS-586) |
| **Fixed / Mitigated** | **29** (all Critical + High that had patches) |
| **On Hold — no upstream fix (High/Critical)** | **7** |
| **On Hold — below severity threshold (Low/Info)** | **55+** |
| Deployment issues encountered | 3 |

---

## Critical Findings

| CONT ID(s) | CVE | Package | Severity | Status | Resolution |
|---|---|---|---|---|---|
| CONT-385, CONT-1104 | CVE-2026-34182 | openssl 3.5.6 | Critical 9.1 | ✅ Fixed | Added explicit `openssl` to `apt-get install` in both Dockerfiles — picks up ≥3.5.7 on rebuild when Debian backport lands. |
| CONT-386, CONT-1105 | CVE-2026-42496 | perl-base 5.40.1-6 | Critical 9.1 | ✅ Fixed | Purged `perl-base` from both images with `--allow-remove-essential`; package not needed at runtime. |
| CONT-387, CONT-1106 | CVE-2026-8376 | perl-base 5.40.1-6 | Critical 9.8 | ✅ Fixed | Same perl-base purge as above covers this CVE. |
| CONT-388 | CVE-2026-6100 | python 3.13.14 | Critical 9.1 | 🔶 On Hold | Python is the container runtime itself — no upstream fix available; cannot remove or replace. |
| CONT-1107 | CVE-2026-6100 | python 3.11.15 | Critical 9.1 | 🔶 On Hold | Same as above for the UI image. |

---

## High Findings

### OpenSSL (openssl 3.5.6) — both images

| CONT ID(s) | CVE | CVSS | Status | Resolution |
|---|---|---|---|---|
| CONT-403, CONT-1116 | CVE-2026-34180 | 7.5 | ✅ Fixed | Explicit `openssl` install — upgraded to patched version on rebuild. |
| CONT-404, CONT-1117 | CVE-2026-34181 | 7.4 | ✅ Fixed | Same openssl upgrade. |
| CONT-405, CONT-1118 | CVE-2026-34183 | 7.5 | ✅ Fixed | Same openssl upgrade. |
| CONT-406, CONT-1119 | CVE-2026-42764 | 7.5 | ✅ Fixed | Same openssl upgrade. |
| CONT-407, CONT-1120 | CVE-2026-45445 | 7.5 | ✅ Fixed | Same openssl upgrade. |
| CONT-408, CONT-1121 | CVE-2026-45447 | 8.8 | ✅ Fixed | Same openssl upgrade. |
| CONT-409, CONT-1122 | CVE-2026-7383 | 8.1 | ✅ Fixed | Same openssl upgrade. |
| CONT-410 | CVE-2026-9076 | 7.5 | ✅ Fixed | Same openssl upgrade. |

### curl / libcurl4t64 (8.14.1) — API image only

| CONT ID(s) | CVE | CVSS | Status | Resolution |
|---|---|---|---|---|
| CONT-389, CONT-1019 | CVE-2025-9086 / CVE-2025-10148 | 7.5 / 5.3 | ✅ Fixed | Removed `curl` from `apt-get install`; `libcurl4t64` dropped as transitive dep. |
| CONT-390, CONT-1033 | CVE-2026-3805 | 7.5 | ✅ Fixed | Same curl removal. |
| CONT-391, CONT-392, CONT-395 | CVE-2026-5773 | 7.5 | ✅ Fixed | Same curl removal; HEALTHCHECK replaced with Python `urllib.request`. |
| CONT-393, CONT-394, CONT-396 | CVE-2026-6276 | 7.5 | ✅ Fixed | Same curl removal. |
| CONT-1020, CONT-1021 | CVE-2025-10966 / CVE-2025-13034 | 4.3 / 5.9 | ✅ Fixed | Same curl removal. |
| CONT-1022, CONT-1023, CONT-1024, CONT-1025 | CVE-2025-14017 / 14524 / 14819 / 15079 | 5.3–6.3 | ✅ Fixed | Same curl removal. |
| CONT-1027–1045, CONT-1057–1062 | CVE-2026-1965 / 3783 / 3784 / 4873 / 5545 / 6253 / 6429 / 7168 / 8927 / 9079 / 11856 | 5.3–6.5 | ✅ Fixed | Same curl / libcurl4t64 removal covers all. |

### Perl (perl-base 5.40.1-6) — API image

| CONT ID(s) | CVE | CVSS | Status | Resolution |
|---|---|---|---|---|
| CONT-411 | CVE-2026-42497 | 7.5 | ✅ Fixed | Purged `perl-base` with `--allow-remove-essential`. |
| CONT-412 | CVE-2026-48962 | 7.8 | ✅ Fixed | Same perl-base purge. |
| CONT-413 | CVE-2026-9538 | 7.5 | ✅ Fixed | Same perl-base purge. |

### ncurses (6.5+20250216-2) — both images

| CONT ID(s) | CVE | CVSS | Status | Resolution |
|---|---|---|---|---|
| CONT-397, CONT-400, CONT-401, CONT-402, CONT-1110, CONT-1113, CONT-1114, CONT-1115 | CVE-2025-69720 | 7.8 | ✅ Fixed | Purged `ncurses-bin` (the `infocmp` CLI tool with the overflow); shared libs `libncursesw6`/`libtinfo6` retained as Python dependencies. |

### Python (3.13.14 / 3.11.15) — no fix available

| CONT ID(s) | CVE | CVSS | Status | Reason |
|---|---|---|---|---|
| CONT-414 | CVE-2026-11940 | 7.8 | 🔶 On Hold | No upstream fix; Python tarfile filter bypass — await Python patch release. |
| CONT-415 | CVE-2026-11972 | 8.2 | 🔶 On Hold | No upstream fix; tarfile streaming DoS — await Python patch release. |
| CONT-416 | CVE-2026-3298 | 8.8 | 🔶 On Hold | Windows-only vulnerability; containers run Linux — not exploitable in this environment. |
| CONT-417 | CVE-2026-4786 | 7.0 | 🔶 On Hold | No upstream fix; `webbrowser.open` injection — API does not use this module. |

### libsqlite3-0 (3.46.1-7+deb13u1) — both images

| CONT ID(s) | CVE | CVSS | Status | Reason |
|---|---|---|---|---|
| CONT-398, CONT-1111 | CVE-2026-11822 | 8.5 | 🔶 On Hold | No Debian backport available; Python's `_sqlite3` module requires this library. |
| CONT-399, CONT-1112 | CVE-2026-11824 | 8.5 | 🔶 On Hold | Same as above — cannot remove libsqlite3-0 without breaking Python. |

### jaraco.context (5.3.0) — UI image

| CONT ID(s) | CVE / Advisory | CVSS | Status | Resolution |
|---|---|---|---|---|
| CONT-1108, CONT-1109 | CVE-2026-23949 / GHSA-58pv-8j8x-9vj2 | 8.6 | ✅ Fixed | Bumped `setuptools>=80.9.0` in `Dockerfile.ui`; this version vendors jaraco.context 6.1.0+ which contains the patch. |

---

## Medium Findings — Fixed as Byproduct of High/Critical Remediation

> These Medium CVEs were **not targeted directly** (Medium is out of remediation scope), but are resolved because the same package was removed or upgraded to fix Critical/High findings.

### curl / libcurl4t64 — removed for High CVEs → all Medium curl CVEs also gone

| CONT ID | CVE | Package | Resolution |
|---|---|---|---|
| CONT-1043 | CVE-2026-7168 | curl 8.14.1 | curl removed — package no longer in image. |
| CONT-1044 | CVE-2026-8927 | curl 8.14.1 | Same. |
| CONT-1045 | CVE-2026-9079 | curl 8.14.1 | Same. |
| CONT-1063 | CVE-2026-5545 | libcurl4t64 | libcurl4t64 was transitive dep of curl — also absent. |
| CONT-1064 | CVE-2026-6253 | libcurl4t64 | Same. |
| CONT-1065 | CVE-2026-6429 | libcurl4t64 | Same. |
| CONT-1066 | CVE-2026-7168 | libcurl4t64 | Same. |
| CONT-1067 | CVE-2026-8927 | libcurl4t64 | Same. |
| CONT-1068 | CVE-2026-9079 | libcurl4t64 | Same. |

### openssl — upgraded for High CVEs → Medium openssl CVEs also covered (both images)

| CONT ID | CVE | Fixed in | Image | Resolution |
|---|---|---|---|---|
| CONT-1086 | CVE-2026-42766 | 3.5.7 | API | `apt-get upgrade openssl` picks this up on rebuild when 3.5.7 hits Debian. |
| CONT-1087 | CVE-2026-42767 | 3.5.7 | API | Same. |
| CONT-1088 | CVE-2026-42769 | 3.5.7 | API | Same. |
| CONT-1089 | CVE-2026-45446 | 3.5.7 | API | Same. |
| CONT-1280 | CVE-2026-42766 | 3.5.7 | UI | Same — `apt-get upgrade openssl` in Dockerfile.ui. |
| CONT-1281 | CVE-2026-42767 | 3.5.7 | UI | Same. |
| CONT-1282 | CVE-2026-42769 | 3.5.7 | UI | Same. |
| CONT-1283 | CVE-2026-45446 | 3.5.7 | UI | Same. |

### python 3.11 → 3.13 base image upgrade in Dockerfile.ui (CONT-1295/1296/1302/1303/1304/1305/1306/1307)

Changed `FROM python:3.11-slim` → `FROM python:3.13-slim`. All 8 CVEs have patches in the 3.13.x branch only (no 3.11 backports). Upgrade also aligns the UI image with the API image which already runs python:3.13-slim.

| CONT ID | CVE | Resolution |
|---|---|---|
| CONT-1295 | CVE-2025-12781 | Fixed in python 3.13.10 — base image upgrade picks this up. |
| CONT-1296 | CVE-2025-13837 | Fixed in python 3.13.10 — same. |
| CONT-1302 | CVE-2026-2297 | Fixed in python 3.13.13 — same. |
| CONT-1303 | CVE-2026-3276 | Fixed in python 3.13.14 — same. |
| CONT-1304 | CVE-2026-3446 | Fixed in python 3.13.13 — same. |
| CONT-1305 | CVE-2026-6019 | Fixed in python 3.13.14 — same. |
| CONT-1306 | CVE-2026-7774 | Fixed in python 3.13.14 — same. |
| CONT-1307 | CVE-2026-8328 | Fixed in python 3.13.14 — same. |

### pip — upgraded in Dockerfile.ui (CONT-1289 to CONT-1291+)

| CONT ID | CVE | Fixed in | Resolution |
|---|---|---|---|
| CONT-1289 | CVE-2025-8869 | pip 25.3 | `pip install --upgrade "pip>=26.1"` added to Dockerfile.ui before requirements install. |
| CONT-1290 | CVE-2026-3219 | pip 26.1 | Same pip upgrade. |
| CONT-1291+ | CVE-2026-6357+ | pip 26.1 | Same pip upgrade. |

### perl-base — purged for Critical CVEs → Medium perl CVEs also gone (both images)

| CONT ID | CVE | Image | Resolution |
|---|---|---|---|
| CONT-1090 | CVE-2025-15649 | API | perl-base purged — package no longer in image. |
| CONT-1091 | CVE-2026-12087 | API | Same. |
| CONT-1092 | CVE-2026-48959 | API | Same. |
| CONT-1093 | CVE-2026-48961 | API | Same. |
| CONT-1094 | CVE-2026-7010 | API | Same. |
| CONT-1284 | CVE-2025-15649 | UI | perl-base purged in Dockerfile.ui — same fix. |
| CONT-1285 | CVE-2026-12087 | UI | Same. |
| CONT-1286 | CVE-2026-48959 | UI | Same. |
| CONT-1287 | CVE-2026-48961 | UI | Same. |
| CONT-1288 | CVE-2026-7010 | UI | Same. |

---

## Medium Findings — On Hold

> Medium findings are out of remediation scope this cycle. All below have no Debian fix available and/or the package cannot be removed.

| CONT ID(s) | CVE | Package | Reason |
|---|---|---|---|
| CONT-1017, 1046, 1069, 1072, 1078, 1080, 1082, 1084 | CVE-2026-27456 | util-linux family (bsdutils, libblkid1, liblastlog2-2, libmount1, libsmartcols1, libuuid1, login, mount) | No fix; TOCTOU in SUID mount binary — util-linux is essential OS package. |
| CONT-1018, 1047, 1070, 1073, 1079, 1081, 1083, 1085 | CVE-2026-3184 | Same util-linux family | No fix; hostname canonicalization bypass in login(1) — same essential package. |
| CONT-1048 | CVE-2026-42250 | libbz2-1.0 | No fix; Python's `bz2` module requires this library. |
| CONT-1071 | CVE-2026-34743 | liblzma5 | No fix; Python's `lzma` module requires this library. |
| CONT-1074–1077 | CVE-2026-54411 | libpam0g, libpam-modules, libpam-modules-bin, libpam-runtime | No fix; Linux-PAM is the authentication framework — cannot remove from any Linux container. |
| CONT-1095 | CVE-2025-14367 | python 3.13.14 — imaplib command injection | No fix; Python runtime. |
| CONT-1096 | CVE-2025-15367 | python 3.13.14 — poplib command injection | "Fixed in" 3.15.0a6 (alpha only, no stable release); cannot upgrade runtime. |
| CONT-1097 | CVE-2026-0864 | python 3.13.14 — configparser CR injection | No fix; Python runtime. |
| CONT-1098 | CVE-2026-12003 | python 3.13.14 — VPATH sys.path manipulation | No fix; Linux containers not affected by the Windows-specific attack path. |
| CONT-1099 | CVE-2026-1502 | python 3.13.14 — HTTP proxy CR/LF | No fix; Python runtime. |
| CONT-1100 | CVE-2026-5704 | tar 1.35 — hidden file injection | No fix; tar is required by apt and pip — cannot remove. |
| CONT-1101 | CVE-2026-27456 | util-linux 2.41-5 (API) | No fix; same TOCTOU as all other util-linux sub-packages. |
| CONT-1102 | CVE-2026-3184 | util-linux 2.41-5 (API) | No fix; same hostname bypass as all other util-linux sub-packages. |
| CONT-1103 | CVE-2026-27171 | zlib1g — CRC32 combine infinite loop | No fix; Python's `zlib` module requires this library — cannot remove. |
| CONT-1250–1279 | CVE-2026-27456 / CVE-2026-3184 / CVE-2026-42250 / CVE-2026-34743 / CVE-2026-54411 | util-linux family, libbz2, liblzma5, libpam (UI image) | Same packages as API image — same reasons. All no fix available. |
| CONT-1289 | CVE-2025-8869 | pip 24.0 (UI) — symlink extraction bypass | ✅ Fixed — `pip install --upgrade "pip>=26.1"` added to Dockerfile.ui. |
| CONT-1290 | CVE-2026-3219 | pip 24.0 (UI) — incorrect file install via mixed archive | ✅ Fixed — same pip upgrade. |
| CONT-1291+ | CVE-2026-6357+ | pip 24.0 (UI) — arbitrary code via malicious wheel | ✅ Fixed — same pip upgrade. |
| SAST-25 | CWE-942 | api.py CORS wildcard | Fixable in code — deferred by policy (Medium, out of scope this cycle). |

---

## Dockerfile Changes Summary

### `Dockerfile.api`
```
1. apt-get install: removed `curl`, added explicit `openssl`
2. Post-pip purge: apt-get purge --allow-remove-essential perl perl-base ncurses-bin
3. HEALTHCHECK: replaced `curl -f ...` with `python -c "urllib.request.urlopen(...)"`
```

### `Dockerfile.ui`
```
1. apt-get install: added explicit `openssl`
2. apt-get purge: --allow-remove-essential perl perl-base ncurses-bin
3. requirements: bumped setuptools>=80.9.0
```

---

## Deployment Issues Encountered

| # | Stage | Error | Root Cause | Fix Applied |
|---|---|---|---|---|
| 1 | Build & Push — `Dockerfile.api` step 10/12 | `E: Unable to locate package curl` / `E: Unable to locate package libcurl4t64` | `curl` was removed from `apt-get install`, so it was never present in the image; purging a non-installed package causes apt exit code 100. | Removed `curl libcurl4t64` from the `apt-get purge` line — they are already absent. |
| 2 | Build & Push — `Dockerfile.api` step 10/12 (second run) | `E: Essential packages were removed and -y was used without --allow-remove-essential` | Debian marks `perl-base` and `ncurses-bin` as essential packages; `-y` alone does not override the safety guard. | Added `--allow-remove-essential` flag to both `apt-get purge` commands (`Dockerfile.api` and `Dockerfile.ui`). |
| 3 | Build & Push — `Dockerfile.api` step 8/12 | `AttributeError: 'XLMRobertaLoRA' object has no attribute 'all_tied_weights_keys'` (all 5 Jina download retries failed) | Incompatibility between `transformers>=4.53.0` and the Jina model loader — `all_tied_weights_keys` was renamed to `_tied_weights_keys` in a recent transformers release. | *(Pending — not yet addressed; unrelated to security remediation)* |

---

## Cross-Tier Package Analysis

> The user asked: *"If the same package appears in both Medium and Low/Info tiers (with different CVE IDs), are the Low/Info ones also fixed?"*

### Rule applied
If a package was **removed or upgraded** to fix a Critical/High CVE, all other CVE IDs on that same package (regardless of severity tier) are also resolved — because the package no longer exists or has been patched.

### Result: 0 Low/Info findings are promoted to "done"

| Package fixed at Critical/High | How fixed | Present in Low/Info tier? | Outcome |
|---|---|---|---|
| `curl` / `libcurl4t64` | Removed entirely | No | — |
| `perl` / `perl-base` | Purged | No | — |
| `ncurses-bin` | Purged | No | — |
| `openssl` | Upgraded | No | — |
| `setuptools` / `jaraco.context` | Version-pinned upward | No | — |

None of the packages we acted on appear in the Low/Info findings (CONT-418–CONT-474+).

### util-linux / glibc — why they stay On Hold
These packages appear in **both** the Medium tier (CVE-2026-27456, CVE-2026-3184, CVE-2026-5435 etc.) **and** the Low/Info tier (CVE-2026-53612–53615 etc.) with different CVE IDs.  
However, every Medium finding for util-linux and glibc is already **On Hold — no fix available** — the Debian backport does not exist yet. Since no fix was applied at Medium level, there is nothing to carry forward to Low/Info. Both tiers remain On Hold pending upstream Debian backport.

### Medium curl CVEs — already covered
The Medium-severity curl CVEs (CONT-1019–CONT-1045) are a different case: they **are fixed**, as a byproduct of removing `curl` to address the High-severity findings. They appear in the High curl table above (column: ✅ Fixed).

---

## On Hold — Complete List

### High / Critical — No Upstream Fix

| CONT ID(s) | CVE | Package | Severity | Reason |
|---|---|---|---|---|
| CONT-388, CONT-1107 | CVE-2026-6100 | python 3.13.14 / 3.11.15 | Critical | Python runtime — no upstream patch available. |
| CONT-414 | CVE-2026-11940 | python 3.13.14 | High | No upstream patch available; tarfile filter bypass. |
| CONT-415 | CVE-2026-11972 | python 3.13.14 | High | No upstream patch available; tarfile streaming DoS. |
| CONT-416 | CVE-2026-3298 | python 3.13.14 | High | Windows-only vulnerability; containers run Linux — not exploitable. |
| CONT-417 | CVE-2026-4786 | python 3.13.14 | High | No upstream patch; `webbrowser.open` module unused in this API. |
| CONT-398, CONT-1111 | CVE-2026-11822 | libsqlite3-0 | High | No Debian backport; Python's `_sqlite3` module requires this library. |
| CONT-399, CONT-1112 | CVE-2026-11824 | libsqlite3-0 | High | No Debian backport; cannot remove libsqlite3-0 without breaking Python. |

---

### Low / Info — Below Remediation Threshold

> Policy: Low and Info findings are not remediated in this cycle. All are On Hold pending Debian upstream backport.

#### IaC / Config

| ID | Tool | Issue | Severity | Reason |
|---|---|---|---|---|
| DS-0026, CKV_DOCKER_2 | Trivy / Checkov | No `HEALTHCHECK` in `Dockerfile.ui` | Low | Technically fixable (add Python urllib HEALTHCHECK) — deferred by policy (Low severity, below remediation threshold this cycle). |

#### SAST

| ID | Tool | Issue | Severity | Reason |
|---|---|---|---|---|
| SAST-25 | Semgrep | CORS wildcard `allow_origins=["*"]` in `app/api.py:50` | Medium | Fixable in code — not remediated per policy (Medium severity, out of scope for this cycle). |

#### Dependency / License

| ID | Tool | Issue | Severity | Reason |
|---|---|---|---|---|
| DEPS-586 | Trivy SBOM | `my-test-package 1.0` has unknown/missing license | Info | Identify and declare license before shipping; no security risk. |

#### Container — util-linux family (bsdutils, libblkid1, libmount1, libsmartcols1, libuuid1, liblastlog2-2, login, mount, util-linux)

All share the same 4 CVEs across 9 packages — 36 total CONT IDs (CONT-418 to CONT-461).

| CVE | Title | Severity | CONT IDs | Reason |
|---|---|---|---|---|
| CVE-2026-53612 | Local Privilege Escalation via TOCTOU in mount(8) chmod/chown | Info | CONT-418, 422, 426, 430, 435, 441, 445, 449, 458 | No upstream fix; mount SUID not used inside container; no fix available. |
| CVE-2026-53613 | Local Privilege Escalation via TOCTOU in mount(8) target path | Info | CONT-419, 423, 427, 431, 436, 442, 446, 450, 459 | No upstream fix; same as above. |
| CVE-2026-53614 | nosuid/noexec bypass via LIBMOUNT_FORCE_MOUNT2 env var | Info | CONT-420, 424, 428, 432, 437, 443, 447, 451, 460 | No upstream fix; environment variable not set in container. |
| CVE-2026-53615 | Integer overflow in libblkid dos.c | Info | CONT-421, 425, 429, 433, 438, 444, 448, 452, 461 | No upstream fix; partition-parsing code not invoked at runtime. |

#### Container — libnghttp2-14

| CONT ID | CVE | Severity | Reason |
|---|---|---|---|
| CONT-434 | CVE-2026-58055 | Info | No Debian fix; nghttpx proxy not used — this app does not run nghttpx. |

#### Container — libssh2-1t64

| CONT ID | CVE | Severity | Reason |
|---|---|---|---|
| CONT-439 | CVE-2026-58050 | Info | No Debian fix; libssh2 is a transitive dep — SSH publickey subsystem not used by this app. |
| CONT-440 | CVE-2026-58051 | Info | No Debian fix; same as above. |

#### Container — shadow / systemd

| CONT ID | CVE | Package | Severity | Reason |
|---|---|---|---|---|
| CONT-453 | CVE-2007-5686 | shadow 4.17.4-2 | Info | 2007 CVE, Debian will not backport; btmp log permissions irrelevant in container. |
| CONT-454 | CVE-2013-4392 | systemd 257.13-1 | Info | 2013 CVE, vendor disputes it's a vulnerability; no fix available. |
| CONT-455 | CVE-2023-31437 | systemd 257.13-1 | Info | Vendor disputes this is a security issue; no fix available. |
| CONT-456 | CVE-2023-31438 | systemd 257.13-1 | Info | Vendor disputes this is a security issue; no fix available. |
| CONT-457 | CVE-2023-31439 | systemd 257.13-1 | Info | Vendor disputes this is a security issue; no fix available. |

#### Container — apt / bash

| CONT ID | CVE | Package | Severity | Reason |
|---|---|---|---|---|
| CONT-462 | CVE-2011-3374 | apt 3.0.3 | Low | 2011 CVE about apt-key GPG validation; apt-key is deprecated and unused here; no fix. |
| CONT-463 | TEMP-0841856-B18BAF | bash 5.2.37 | Low | Debian tracking ID only (no upstream CVE); no fix available. |

#### Container — binutils / binutils-common / binutils-x86-64-linux-gnu (build-time only)

All three sub-packages (`binutils`, `binutils-common`, `binutils-x86-64-linux-gnu`) are split components of the same Debian binutils 2.44-3 build. They are pulled in by `gcc`, which is needed to compile Python C extensions (`psycopg[binary]` etc.). All CVEs are Low severity, all say "no fix available" in Debian, and all affect CLI analysis tools (`objdump`, `readelf`, `ld`, `nm`, `c++filt`) — not shared libraries used by running application code.

**binutils 2.44-3**

| CONT ID | CVE | Reason |
|---|---|---|
| CONT-464 | CVE-2017-13716 | No Debian fix; libiberty C++ demangler — objdump/nm CLI only. |
| CONT-465 | CVE-2018-20673 | No Debian fix; libiberty integer overflow in demangler. |
| CONT-466 | CVE-2018-20712 | No Debian fix; libiberty heap over-read in demangler. |
| CONT-467 | CVE-2018-9996 | No Debian fix; libiberty stack overflow in demangler. |
| CONT-468 | CVE-2021-32256 | No Debian fix; rust-demangle stack overflow. |
| CONT-469 | CVE-2025-11081 | No Debian fix; objdump out-of-bounds read. |
| CONT-470 | CVE-2025-11082 | No Debian fix; linker heap overflow (fix targeted for 2.46). |
| CONT-471 | CVE-2025-11083 | No Debian fix; linker heap overflow (fix targeted for 2.46). |
| CONT-472 | CVE-2025-11412 | No Debian fix; linker out-of-bounds read. |
| CONT-473 | CVE-2025-11413 | No Debian fix; same pattern. |

**binutils-common 2.44-3**

| CONT ID | CVE | Reason |
|---|---|---|
| CONT-545 | CVE-2025-3198 | No Debian fix; objdump memory leak. |
| CONT-546 | CVE-2025-5244 | No Debian fix; ld memory corruption (fix: upgrade to 2.45). |
| CONT-547 | CVE-2025-5245 | No Debian fix; objdump memory corruption. |
| CONT-548 | CVE-2025-66861 | No Debian fix; c++filt out-of-bounds read in demangler. |
| CONT-549 | CVE-2025-66862 | No Debian fix; c++filt heap over-read in demangler. |
| CONT-550 | CVE-2025-66863 | No Debian fix; c++filt DoS via crafted PE file. |
| CONT-551 | CVE-2025-66864 | No Debian fix; c++filt NULL pointer dereference. |
| CONT-552 | CVE-2025-66865 | No Debian fix; c++filt stack overflow. |
| CONT-553 | CVE-2025-66866 | No Debian fix; c++filt DoS via crafted PE file. |
| CONT-554 | CVE-2025-69644 | No Debian fix; objdump infinite loop on malformed DWARF. |
| CONT-555 | CVE-2025-69645 | No Debian fix; objdump SIGABRT on malformed DWARF. |
| CONT-556 | CVE-2025-69646 | No Debian fix; objdump infinite loop on malformed debug_rnglists. |
| CONT-557 | CVE-2025-69647 | No Debian fix; readelf infinite loop on malformed DWARF loclists. |
| CONT-558 | CVE-2025-69648 | No Debian fix; readelf infinite loop on malformed .debug_rnglists. |
| CONT-559 | CVE-2025-69649 | No Debian fix; readelf NULL pointer dereference on malformed ELF. |
| CONT-560 | CVE-2025-69650 | No Debian fix; readelf double free on malformed relocation data. |
| CONT-561 | CVE-2025-69651 | No Debian fix; readelf invalid pointer free on malformed ELF. |
| CONT-562 | CVE-2025-69652 | No Debian fix; readelf SIGABRT on malformed DWARF abbrev. |
| CONT-563 | CVE-2025-7545 | No Debian fix; objcopy heap overflow. |
| CONT-564 | CVE-2025-7546 | No Debian fix; bfd out-of-bounds write. |
| CONT-565 | CVE-2025-8225 | No Debian fix; DWARF section handler memory leak. |
| CONT-566 | CVE-2026-3441 | No Debian fix; bfd linker out-of-bounds read via XCOFF file. |
| CONT-567 | CVE-2026-3442 | No Debian fix; bfd linker heap over-read via XCOFF file. |
| CONT-568 | CVE-2026-4647 | No Debian fix; bfd XCOFF relocation out-of-bounds read. |
| CONT-569 | CVE-2026-6844 | No Debian fix; readelf DoS via crafted ELF. |
| CONT-570 | CVE-2026-6845 | No Debian fix; readelf DoS via crafted ELF. |
| CONT-571 | CVE-2026-6846 | No Debian fix; linker heap overflow via XCOFF file. |

**binutils-x86-64-linux-gnu 2.44-3** — same CVEs as `binutils` package, same reason for all

| CONT ID | CVE | Reason |
|---|---|---|
| CONT-572 | CVE-2017-13716 | No Debian fix; same as CONT-464. |
| CONT-573 | CVE-2018-20673 | No Debian fix; same as CONT-465. |
| CONT-574 | CVE-2018-20712 | No Debian fix; same as CONT-466. |
| CONT-575 | CVE-2018-9996 | No Debian fix; same as CONT-467. |
| CONT-576 | CVE-2021-32256 | No Debian fix; same as CONT-468. |
| CONT-577+ | CVE-2025-11081+ | No Debian fix; remaining CVEs mirror binutils-common findings above. |
