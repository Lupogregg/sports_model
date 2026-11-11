# Registers the daily Windows scheduled tasks for sports_model (current user, no admin needed).
#   sports_model morning : 10:00 every day -> python daily_run.py morning
#   sports_model rescan  : 16:30 every day -> python daily_run.py rescan
# Runs only while you are logged on; a run missed while the PC was off starts when it is next on.
# Remove with:  Unregister-ScheduledTask -TaskName "sports_model morning","sports_model rescan" -Confirm:$false
param([string]$Morning = "10:00", [string]$Rescan = "16:30")

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root "venv\Scripts\python.exe"
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -DontStopIfGoingOnBatteries -AllowStartIfOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1)

foreach ($t in @(@{Name = "sports_model morning"; Mode = "morning"; At = $Morning},
                 @{Name = "sports_model rescan"; Mode = "rescan"; At = $Rescan})) {
    $action = New-ScheduledTaskAction -Execute $python -Argument "daily_run.py $($t.Mode)" -WorkingDirectory $root
    $trigger = New-ScheduledTaskTrigger -Daily -At $t.At
    Register-ScheduledTask -TaskName $t.Name -Action $action -Trigger $trigger -Settings $settings `
        -Description "sports_model daily_run.py $($t.Mode)" -Force | Out-Null
    Write-Output "Registered '$($t.Name)' daily at $($t.At)"
}
