function p = provenance
%PROVENANCE Source revision, MATLAB version and machine summary.
root = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
[status, revision] = system(sprintf('git -C "%s" rev-parse HEAD', root));
if status ~= 0
    revision = 'unavailable';
end
[status, tree] = system(sprintf('git -C "%s" status --porcelain --untracked-files=no', root));
processor = string(getenv('PROCESSOR_IDENTIFIER'));
if ispc
    try
        processor = string(winqueryreg('HKEY_LOCAL_MACHINE', ...
            'HARDWARE\DESCRIPTION\System\CentralProcessor\0', 'ProcessorNameString'));
    catch
    end
end
p = struct('RepositoryCommit', string(strtrim(revision)), ...
    'TrackedTreeClean', status == 0 && isempty(strtrim(tree)), ...
    'MATLABVersion', string(version), 'Computer', string(computer), ...
    'Processor', strtrim(processor), 'ThreadLimit', maxNumCompThreads);
end
