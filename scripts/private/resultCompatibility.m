function [runs, embedded] = resultCompatibility(root, runs, options)
% Validate persisted outputs without running experiments or loading test pixels.
embedded = struct('Path', {}, 'Type', {}, 'State', {}, 'Detail', {}, 'Bytes', {});
if isempty(runs)
    return
end
training = [];
trainingError = "";
try
    [options.TrainingPath, options.TestingPath] = ...
        finalInternal.resolveTrainingPath(options.TrainingPath, options.TestingPath);
    training = demoCatalogTraining(options);
    defaults = defaultPipelineConfig();
    training.Preprocessing = defaults.Preprocessing;
catch cause
    trainingError = string(cause.message);
end
values = cell(size(runs));
for k = 1:numel(runs)
    row = runs(k);
    if row.State == "Incomplete" || row.Type == "Independent test"
        continue
    end
    path = fullfile(root, row.Path);
    try
        [identity, values{k}, detail] = verifySaved(path, row.Type, options);
        if isempty(identity)
            runs(k).Detail = detail;
        elseif isempty(training)
            runs(k).Detail = "Training data could not be verified: " + trainingError;
        elseif identity.SampleCount == training.SampleCount && finalInternal.recordedProfile(identity) == finalInternal.recordedProfile(training) && ...
                strcmpi(identity.Digest, training.Digest)
            mismatch = "";
            if isfield(identity, 'DiagnosticManifest')
                mismatch = demoPresentation.diagnosticMismatch(identity.DiagnosticManifest, training);
            end
            if mismatch == ""
                runs(k).State = "Compatible";
                runs(k).Detail = detail;
            else
                runs(k).State = "Incompatible";
                runs(k).Detail = mismatch;
            end
        else
            runs(k).State = "Incompatible";
            runs(k).Detail = "Training fingerprint, sample count or data scope differs.";
        end
    catch cause
        [runs(k).State, runs(k).Detail] = failedValidation(cause);
    end
end

models = find([runs.Type] == "Final models" & ~cellfun(@isempty, values));
for k = find([runs.Type] == "Independent test" & [runs.State] ~= "Incomplete")
    path = fullfile(root, runs(k).Path);
    try
        [metadata, ~] = demoTestAttempt(path, []);
        for model = models
            if belongsTo(metadata, values{model}.Info)
                [runs(k).State, runs(k).Detail] = attemptState(path, runs(model), values{model}.Info);
                break
            end
        end
        if runs(k).Detail == ""
            runs(k).Detail = "The original frozen bundle could not be verified.";
        end
    catch cause
        [runs(k).State, runs(k).Detail] = failedValidation(cause);
    end
end
for model = find([runs.Type] == "Final models")
    % Embedded attempts are included in the final bundle's filesystem unit.
    row = runs(model);
    attempts = row.Directories((startsWith(row.Directories, "independent-test/attempt-") | ...
        startsWith(row.Directories, "general-evaluation/attempt-") | ...
        startsWith(row.Directories, "retrospective-validation/attempt-")) & ...
        count(row.Directories, "/") == 1);
    for attempt = attempts.'
        path = row.Path + "/" + attempt;
        try
            if endsWith(attempt, ".incomplete") || row.State == "Incomplete"
                state = "Incomplete";
                detail = "Uncommitted independent attempt.";
            elseif isempty(values{model})
                [~, ~] = demoTestAttempt(fullfile(root, path), []);
                state = "Unverified";
                detail = "The enclosing frozen bundle could not be verified.";
            else
                [state, detail] = attemptState(fullfile(root, path), row, values{model}.Info);
            end
        catch cause
            [state, detail] = failedValidation(cause);
        end
        files = row.Files(startsWith(string({row.Files.Path}), attempt + "/"));
        embedded(end+1) = struct('Path', path, 'Type', "Independent test", 'State', state, ...
            'Detail', detail, 'Bytes', sum([files.Bytes])); %#ok<AGROW>
        if row.State == "Incompatible" && state ~= "Incompatible"
            runs(model).State = "Unverified";
            runs(model).Detail = "Retained with an embedded attempt whose compatibility could not be established.";
        end
    end
end
% Keep a final bundle if a linked standalone attempt will be retained.
for k = find([runs.Type] == "Independent test" & [runs.State] ~= "Incompatible")
    try
        metadata = demoTestAttempt(fullfile(root, runs(k).Path), []);
    catch
        continue
    end
    for model = models
        if runs(model).State == "Incompatible" && belongsTo(metadata, values{model}.Info)
            runs(model).State = "Unverified";
            runs(model).Detail = "Retained because a standalone attempt references this bundle.";
        end
    end
end
for k = find([runs.Type] == "Nested" & [runs.State] == "Incompatible")
    recommendation = fullfile(root, runs(k).Path, "configuration-recommendations.json");
    if ~isfile(recommendation)
        continue
    end
    hash = finalInternal.checksum(recommendation, true);
    for model = models
        provenance = values{model}.Info.SelectionProvenance;
        if runs(model).State ~= "Incompatible" && isfield(provenance, 'RecommendationFileSHA256') && ...
                strcmpi(hash, provenance.RecommendationFileSHA256)
            runs(k).State = "Unverified";
            runs(k).Detail = "Retained because a saved final bundle references these recommendations.";
            break
        end
    end
end
runs = describePairings(root, runs, values);
end

function [identity, value, detail] = verifySaved(path, type, options)
identity = [];
value = [];
detail = "Figure export has no dataset provenance.";
switch type
    case {"Baseline", "Nested"}
        meta = jsondecode(fileread(fullfile(path, "experiment-metadata.json")));
        options.TrainingProfile = finalInternal.recordedProfile(meta.Dataset);
        options.Synthetic = options.TrainingProfile == "synthetic";
        stage = 1 + (type == "Nested");
        [value, detail] = demoCatalogStage(stage, path, options, []);
        identity = datasetIdentity(meta.Dataset.DecodedSHA256, meta.Dataset.NumImages, options.Synthetic);
        identity.TrainingProfile = options.TrainingProfile;
    case "Final models"
        frozen = jsondecode(fileread(fullfile(path, "frozen-configurations.json")));
        options.TrainingProfile = finalInternal.recordedProfile(frozen);
        options.Synthetic = frozen.Synthetic;
        [value, detail] = demoCatalogStage(3, path, options, []);
        value = rmfield(value, 'Pipelines');
        info = value.Info;
        identity = datasetIdentity(info.TrainingDecodedSHA256, info.NumTrainingSamples, info.Synthetic);
        identity.TrainingProfile = options.TrainingProfile;
    case {"PCA diagnostic", "LDA diagnostic"}
        kind = lower(extractBefore(type, " "));
        [~, meta] = demoPresentation.readDiagnostic(path, kind);
        identity = datasetIdentity(meta.DatasetSHA256, meta.NumSamples, endsWith(string(meta.Scope), " | Synthetic fixture"));
        if isfield(meta,'TrainingProfile')
            identity.TrainingProfile = meta.TrainingProfile;
        end
        identity.DiagnosticManifest = meta;
        detail = "Validated projection | source commit " + string(meta.Revision);
    case "Full pipeline"
        manifest = readPipelineManifest(path);
        assert(strcmp(manifest.Status, 'Completed'), 'genderRecognition:DemoIncompleteRun', ...
            'Pipeline status: %s.', manifest.Status);
        verifyPipelineArtifacts(manifest);
        if strcmp(manifest.SourceDigest, pipelineSource())
            identity = manifest.Dataset;
            detail = "Verified pipeline stages | source commit " + string(manifest.Revision);
        else
            detail = "Pipeline artifacts verified; current computational source differs.";
        end
end
end

function identity = datasetIdentity(digest, count, synthetic)
identity = struct('Digest', string(digest), 'SampleCount', count, 'Synthetic', synthetic);
end

function [state, detail] = failedValidation(cause)
state = "Corrupt";
if strcmp(cause.identifier, 'genderRecognition:DemoIncompleteRun')
    state = "Incomplete";
elseif strcmp(cause.identifier, 'genderRecognition:DemoProvenanceUnavailable')
    state = "Unverified";
end
detail = string(cause.message);
end

function yes = belongsTo(metadata, info)
if isfield(metadata, 'ModelManifestSHA256')
    yes = strcmpi(metadata.ModelManifestSHA256, info.ManifestSHA256);
else
    yes = string(metadata.TrainingConfigurationSHA256) == info.ConfigurationSHA256 && ...
        string(metadata.FrozenUTC) == info.FrozenUTC && string(metadata.TrainingCompletedUTC) == info.CompletedUTC;
end
end

function [state, detail] = attemptState(path, model, info)
if endsWith(path, ".incomplete")
    state = "Incomplete";
    detail = "Uncommitted independent attempt.";
    return
end
[meta, ~] = demoTestAttempt(path, info);
state = model.State;
detail = "Linked to " + model.Path + " | " + string(meta.Status);
if string(meta.Status) ~= "complete"
    state = "Incomplete";
end
end

function runs = describePairings(root, runs, values)
baseline = find([runs.Type] == "Baseline" & [runs.State] == "Compatible");
nested = find([runs.Type] == "Nested" & [runs.State] == "Compatible");
final = find([runs.Type] == "Final models" & [runs.State] == "Compatible");
if isempty(baseline) || isempty(nested) || isempty(final)
    return
end
paired = false(size(runs));
for a = baseline
    for b = nested
        for c = final
            try
                verifyDemoArtifacts(values{a}, values{b}, values{c}.Info, [], false);
                paired([a b c]) = true;
            catch
                % An alternative fold assignment is not proof of a dataset mismatch.
            end
        end
    end
end
for k = [baseline nested final]
    if ~paired(k)
        runs(k).Detail = runs(k).Detail + " | No matching complete demonstration combination at " + root;
    end
end
end
