"""Extract PowerShell syntax using a fixed parser program. Input is data on stdin."""
import json
import os
import shutil
import subprocess
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from serve.api.review_commands import PolicyError, require
from serve.api.review_drivers import _installed_pwsh


def host():
    resolved = shutil.which("pwsh")
    require(resolved, "PowerShell 7 is required to inspect report scripts.")
    path = Path(resolved)
    if os.name == "nt":
        require("ProgramFiles" in os.environ and _installed_pwsh(path, Path(os.environ["ProgramFiles"])),
                "Unexpected PowerShell executable.")
    else:
        require(path.is_absolute() and (path.resolve().is_relative_to("/usr")
                or path.resolve().is_relative_to("/opt/microsoft/powershell")),
                "Expected a system PowerShell installation.")
    return str(path)


# Only the parser program is executable. No expansion, compilation or invocation
# of submitted text, including nested expressions and type names.
_PARSE = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$source = [Console]::In.ReadToEnd()
$tokens = $errors = $null
$tree = [System.Management.Automation.Language.Parser]::ParseInput($source,[ref]$tokens,[ref]$errors)
function Reject($at, $construct) {
    [Console]::Out.Write((@{line=$at.Extent.StartLineNumber; rejected=$construct} | ConvertTo-Json -Compress))
    exit 0
}
if ($errors.Count) { Reject $errors[0] 'syntax error' }
if ($tree.ScriptRequirements -or $tree.UsingStatements.Count) { Reject $tree 'module directive' }
$nodes = $tree.FindAll({$true},$true)
if ($nodes.Count -gt 6000) { Reject $tree 'node limit' }
$locations = [Collections.Generic.List[int]]::new()
$kinds = @{}
$events = @(foreach ($n in $nodes) {
    $k = $n.GetType().Name -replace 'Ast$',''
    $kinds[$k] = 1
    if ($k -in 'Command','VariableExpression','AssignmentStatement','ForEachStatement','InvokeMemberExpression',
        'MemberExpression','TypeExpression','TypeConstraint','BinaryExpression','UnaryExpression','FunctionDefinition','Parameter') {
        $locations.Add($n.Extent.StartLineNumber)
    }
    switch ($k) {
        Command {
            if ($n.Redirections.Count) { Reject $n 'redirection' }
            if (!$n.GetCommandName() -and !($allowGenerator -and $n.InvocationOperator -eq 'Ampersand' -and
                $n.CommandElements[0].Extent.Text -ceq '$suitesCmd')) { Reject $n 'dynamic command invocation' }
            if ($n.GetCommandName() -in 'pwsh','pwsh.exe','powershell','powershell.exe') {
                for ($a = $n.Parent; $a -and $a -ne $tree; $a = $a.Parent) {
                    if ($a -is [System.Management.Automation.Language.LoopStatementAst] -or
                        $a -is [System.Management.Automation.Language.ScriptBlockExpressionAst]) { Reject $n 'nested host invocation' }
                }
            }
            ,@('cmd',[string]$n.GetCommandName(),$n.InvocationOperator.ToString(),@($n.CommandElements.ForEach({$_.Extent.Text})),$n.Extent.StartOffset)
        }
        CommandExpression { if ($n.Redirections.Count) { Reject $n 'redirection' } }
        Pipeline { if ($n.Background) { Reject $n 'background pipeline' } }
        VariableExpression {
            if ($n.Splatted) { Reject $n 'splatting' }
            ,@('var',$n.VariablePath.UserPath)
        }
        AssignmentStatement {
            ,@('set',$n.Left.Extent.Text,$n.Operator.ToString(),$n.Right.Extent.Text,
                ($n.Parent -eq $tree.EndBlock),$n.Extent.StartOffset,$n.Parent.Extent.EndOffset)
        }
        ForEachStatement {
            if ($n.Flags -ne 0) { Reject $n 'parallel loop' }
            ,@('loop',$n.Variable.VariablePath.UserPath,$n.Condition.Extent.Text,
                $n.Body.Extent.StartOffset,$n.Body.Extent.EndOffset)
        }
        InvokeMemberExpression {
            if ($n.Static -and $n.Member.Extent.Text -in 'WriteAllText','WriteAllLines' -and
                $n.Parent.Parent.Parent -ne $tree.EndBlock) { Reject $n 'nested write' }
            ,@('call',$n.Expression.Extent.Text,$n.Member.Extent.Text,$n.Static,@($n.Arguments | ForEach-Object { $_.Extent.Text }),$n.Extent.StartOffset)
        }
        MemberExpression { ,@('prop',$n.Member.Extent.Text,$n.Static) }
        TypeExpression { ,@('type',$n.TypeName.FullName) }
        TypeConstraint { ,@('type',$n.TypeName.FullName) }
        BinaryExpression { ,@('op',$n.Operator.ToString()) }
        UnaryExpression { ,@('op',$n.TokenKind.ToString(),$n.Child.Extent.Text) }
        FunctionDefinition { ,@('function',$n.Name) }
        Parameter {
            if ($n.Parent -eq $tree.ParamBlock) {
                ,@('param',$n.Name.VariablePath.UserPath,$n.Extent.Text,$n.DefaultValue.Extent.Text)
            } else {
                ,@('local',$n.Name.VariablePath.UserPath)
            }
        }
        SwitchStatement { if ($n.Flags.ToString() -match 'File') { Reject $n 'file switch' } }
        Attribute { if ($n.TypeName.FullName -notin 'Parameter','CmdletBinding') { Reject $n 'attribute' } }
        ScriptBlock { if ($n.BeginBlock -or $n.ProcessBlock -or $n.CleanBlock -or $n.DynamicParamBlock) { Reject $n 'script block lifecycle' } }
    }
})
$top = @($tree.EndBlock.Statements | ForEach-Object { ,@($_.Extent.StartLineNumber,$_.Extent.EndLineNumber,$_.Extent.Text) })
@{kinds=@($kinds.Keys);events=@($events);locations=$locations;top=$top} | ConvertTo-Json -Depth 6 -Compress
"""


_current = ContextVar("review_syntax", default=None)


@contextmanager
def syntax_cache(cache):
    """Reuse syntax only for identical source during the pre/post verdict checks."""
    token = _current.set(cache)
    try:
        yield
    finally:
        _current.reset(token)


def parse(source, *, generator=False):
    require(0 < len(source.encode()) <= 65536 and "\0" not in source,
            "PowerShell report source is empty or too large.")
    exe = host()
    cache = _current.get()
    key = exe, source, generator
    if cache is not None and key in cache:
        return cache[key]
    program = ("$allowGenerator=$true\n" if generator else "$allowGenerator=$false\n") + _PARSE
    try:
        result = subprocess.run([exe, "-NoLogo", "-NonInteractive", "-NoProfile", "-Command", program],
                                input=source.encode(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                cwd=Path(exe).parent, timeout=4, check=True,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        data = json.loads(result.stdout.decode("utf-8-sig"))
        if isinstance(data, dict) and "rejected" in data:
            raise PolicyError(f"PowerShell line {data['line']}: {data['rejected']} requires manual review.")
        require(isinstance(data, dict) and isinstance(data.get("events"), list)
                and all(isinstance(e, list) and len(e) >= 2 for e in data["events"])
                and isinstance(data.get("kinds"), list), "Invalid PowerShell parser response.")
        if cache is not None and len(cache) < 4:
            cache[key] = data
        return data
    except (OSError, subprocess.SubprocessError, UnicodeError, json.JSONDecodeError) as exc:
        raise PolicyError("PowerShell parser unavailable, timed out or returned invalid data.") from exc
