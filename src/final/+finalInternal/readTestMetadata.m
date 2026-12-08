function [metadata, stage] = readTestMetadata(directory)
%READTESTMETADATA Read both legacy and current testing attempt metadata.
metadata = jsondecode(fileread(fullfile(directory, 'test-metadata.json')));
if ~isfield(metadata, 'EvaluationMode')
    metadata.EvaluationMode = 'official';
end
mode = string(metadata.EvaluationMode);
stage = finalInternal.testScope(mode, metadata.Synthetic);
assert(ismember(metadata.SchemaVersion, [1 2]) && (metadata.SchemaVersion == 2 || mode ~= "general") && ...
    any(string(metadata.Status) == ["complete", "unavailable", "blocked", "incomplete"]) && ...
    metadata.OfficialEvaluation == (string(metadata.Status) == "complete" && ~metadata.Synthetic && mode == "official"), ...
    'genderRecognition:FinalArtifactInvalid', 'Invalid independent attempt metadata.');
end
