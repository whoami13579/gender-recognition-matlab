function pipelineWrite(path, value)
% Publish complete JSON only. Each invocation has its own run directory.
tmp = string(tempname(fileparts(path)));
cleanup = onCleanup(@() removeTemporary(tmp));
finalInternal.writeJSON(tmp, value);
[ok, message] = movefile(tmp, path, 'f');
assert(ok, 'genderRecognition:PipelineWrite', '%s', message);
end

function removeTemporary(path)
if isfile(path)
    delete(path);
end
end
