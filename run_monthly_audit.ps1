# 월간 운영 1단계 — 데이터 감사 (운영 런북 §2)
# 사용: powershell -ExecutionPolicy Bypass -File run_monthly_audit.ps1
#  또는 PS 창에서: .\run_monthly_audit.ps1

# 콘솔·파이프 인코딩을 UTF-8로 고정 (엔진의 UTF-8 출력과 정합 — 한글 깨짐 방지)
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

New-Item -ItemType Directory -Force -Path logs, snapshots | Out-Null
$ym = Get-Date -Format yyyyMM
$log = "logs\audit_$ym.log"

Write-Host "=== 월간 감사 실행 → $log ===" -ForegroundColor Cyan
python etf_hmm_p1_audit.py audit 2>&1 | Tee-Object -FilePath $log

Write-Host ""
Write-Host "=== 체크리스트 (런북 §2) ===" -ForegroundColor Cyan
Write-Host "[ ] SUMMARY에 FAIL 0"
Write-Host "[ ] OECD_CLI stale PASS + 최종 관측 2개월 이내"
Write-Host "[ ] 가격 결측이 '상장 전'으로만 분류"
Write-Host "[ ] config hash = 458bfeb837d7 / (tables hash = 5010d1cad0e2)"
Write-Host ""
Write-Host "전부 통과 시 → 판정 확인 후 의사결정 로그 기록 (런북 §3)" -ForegroundColor Yellow
