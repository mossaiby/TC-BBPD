# Keep Windows from idle-sleeping while the flag file exists (no settings are changed).
# Usage: powershell -NoProfile -File keepawake.ps1 <flag file>
param([string]$flag)
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
while (Test-Path $flag) { Start-Sleep -Seconds 60 }
[W.P]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
