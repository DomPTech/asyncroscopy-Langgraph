"""Windows credential prompt. Only the parent process receives the form values."""

import json
import os
import subprocess

FORM = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
[System.Windows.Forms.Application]::EnableVisualStyles()
$form = New-Object System.Windows.Forms.Form
$form.Text = 'Claude + Valency connection'
$form.StartPosition = 'CenterScreen'
$form.FormBorderStyle = 'FixedDialog'
$form.MaximizeBox = $false
$form.MinimizeBox = $false
$form.Font = New-Object System.Drawing.Font('Segoe UI', 10)
$boxes = @{}
$fields = [ordered]@{}
if ($env:VALENCY_CHECK_ONLY -ne '1') {
    $fields['ANTHROPIC_WORKSPACE_ID'] = 'Claude workspace ID   (wrkspc_...)'
    $fields['ANTHROPIC_API_KEY'] = 'Claude API key   (sk-ant-...)'
}
$fields['VALENCY_TOKEN'] = 'Valency access token   (token value only)'
function Paste-CredentialValue($target) {
    try {
        $text = [System.Windows.Forms.Clipboard]::GetText().Trim()
        if (!$text) { $notice.Text = 'Clipboard is empty. Copy the value first.'; return }
        $target.Text = $text
        $notice.Text = "Pasted $($target.AccessibleName). Value hidden."
    } catch { $notice.Text = 'Clipboard busy. Copy the value and try again.' }
}
$y = 16
foreach ($name in $fields.Keys) {
    $label = New-Object System.Windows.Forms.Label
    $label.Text = $fields[$name]
    $label.SetBounds(18,$y,490,24)
    $box = New-Object System.Windows.Forms.TextBox
    $box.SetBounds(18,($y+26),394,30)
    $box.UseSystemPasswordChar = $true
    $box.AccessibleName = $fields[$name].Split('(')[0].Trim()
    $box.Add_KeyDown({
        param($sender, $eventArgs)
        if ($eventArgs.Control -and $eventArgs.KeyCode -eq [System.Windows.Forms.Keys]::V) {
            $eventArgs.SuppressKeyPress = $true
            Paste-CredentialValue $sender
        }
    })
    if ($name -ne 'ANTHROPIC_API_KEY') {
        $box.Text = [string][Environment]::GetEnvironmentVariable($name)
    }
    $boxes[$name] = $box
    $paste = New-Object System.Windows.Forms.Button
    $paste.Text = 'Paste'
    $paste.SetBounds(420,($y+23),86,32)
    $paste.Tag = $box
    $paste.Add_Click({ Paste-CredentialValue $this.Tag })
    $form.Controls.AddRange(@($label,$box,$paste))
    $y += 69
}
$notice = New-Object System.Windows.Forms.Label
$notice.SetBounds(18,$y,490,48)
$notice.Text = 'Use Paste or Ctrl+V. Leave the workspace ID blank only for workspace-scoped Claude keys.'
if ($fields.Count -eq 1) { $notice.Text = 'Use Paste or Ctrl+V. Only Bond is needed for discovery.' }
$cancel = New-Object System.Windows.Forms.Button
$cancel.Text = 'Cancel'
$cancel.DialogResult = 'Cancel'
$cancel.SetBounds(294,($y+50),100,34)
$connect = New-Object System.Windows.Forms.Button
$connect.Text = 'Connect'
$connect.SetBounds(406,($y+50),100,34)
$connect.Add_Click({
    foreach ($key in $fields.Keys) {
        $v = $boxes[$key].Text.Trim()
        if ($key -eq 'ANTHROPIC_WORKSPACE_ID') {
            if ($v -and $v -cnotmatch '^wrkspc_[a-zA-Z0-9]+$') {
                $notice.Text = 'The Claude workspace ID must start with wrkspc_. Check the first field.'
                return
            }
        } elseif ($key -eq 'ANTHROPIC_API_KEY' -and $v -cnotmatch '^sk-ant-\S+$') {
            $notice.Text = 'Paste the full Claude API key starting with sk-ant-.'
            return
        } elseif ($key -eq 'VALENCY_TOKEN' -and (!$v -or $v -match '^(sk-ant-|wrkspc_)|\s|\.\.\.')) {
            $notice.Text = 'Paste the full Valency token without the name or Bearer prefix.'
            return
        }
    }
    $form.DialogResult = 'OK'
})
$form.Controls.AddRange(@($notice,$cancel,$connect))
$form.AcceptButton = $connect
$form.CancelButton = $cancel
$form.ClientSize = New-Object System.Drawing.Size(526,($y+102))
$form.Add_Shown({ $form.Activate(); $form.BringToFront() })
try {
    if ($form.ShowDialog() -eq 'OK') {
        $values = @{}
        foreach ($key in $fields.Keys) { $values[$key] = $boxes[$key].Text.Trim() }
        [Console]::Out.Write(($values | ConvertTo-Json -Compress))
    }
} finally { $form.Dispose() }
"""


def popup_credentials(check):
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-STA", "-Command", FORM],
        capture_output=True,
        env={**os.environ, "VALENCY_CHECK_ONLY": "1" if check else "0"},
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if result.returncode:
        raise RuntimeError(
            "Windows could not open the credential dialog. Run without --popup for terminal entry."
        )
    if not result.stdout.strip():
        return False
    os.environ.update(json.loads(result.stdout))
    return True
