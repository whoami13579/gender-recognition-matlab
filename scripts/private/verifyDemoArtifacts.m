function verifyDemoArtifacts(baseline, nested, final, training, verbose)
% Check related saved records before displaying a combined result.
if nargin < 4
    training = [];
end
if nargin < 5
    verbose = true;
end
hasBaseline = strlength(baseline.OutputDirectory) > 0;
hasNested = strlength(nested.OutputDirectory) > 0;
if verbose && hasBaseline + hasNested + ~isempty(final) + ~isempty(training) < 2
    return
end
if hasBaseline
    baselineData = cvIdentity(baseline, "baseline CV");
    if ~isempty(training)
        compareIdentity(baselineData, training);
    end
end
if hasNested
    nestedData = cvIdentity(nested, "nested CV");
    if ~isempty(training)
        compareIdentity(nestedData, training);
    end
end
if hasBaseline && hasNested
    compareIdentity(baselineData, nestedData);
    assert(isequal(baseline.Partition.SampleToFold(:), nested.Partition.SampleToFold(:)), ...
        'genderRecognition:DemoArtifactMismatch', ...
        ['The baseline CV (%s) and nested CV (%s) outer-fold assignments differ. ' ...
        'Choose matching runs or inspect each with CVMode.'], baseline.OutputDirectory, nested.OutputDirectory);
end
if ~isempty(final)
    finalData = identity("final model bundle", final.OutputDirectory, final.TrainingDecodedSHA256, ...
        final.NumTrainingSamples, finalInternal.recordedProfile(final));
    if ~isempty(training)
        compareIdentity(finalData, training);
    end
    if hasBaseline
        compareIdentity(baselineData, finalData);
    end
    if hasNested
        compareIdentity(nestedData, finalData);
    end
    if isfield(final.Comparison, 'OuterAssignment')
        for run = {baseline, nested}
            if strlength(run{1}.OutputDirectory) > 0
                assert(isequal(run{1}.Partition.SampleToFold(:), final.Comparison.OuterAssignment(:)), ...
                    'genderRecognition:DemoArtifactMismatch', ...
                    'The selected CV folds (%s) differ from the final bundle handoff (%s).', ...
                    run{1}.OutputDirectory, final.OutputDirectory);
            end
        end
    end
    verifySelection(final, nested, hasNested, verbose);
end
if verbose
    fprintf('Training artifact compatibility verified using saved dataset identity and available fold assignments.\n');
end
end

function data = cvIdentity(run, name)
dataset = run.Metadata.Dataset;
assert(all(isfield(dataset, {'DecodedSHA256','NumImages'})) && isfield(run.Partition, 'SampleToFold'), ...
    'genderRecognition:DemoProvenanceUnavailable', ...
    'Compatibility could not be established. The %s run lacks dataset or fold provenance (%s).', ...
    name, run.OutputDirectory);
data = identity(name, run.OutputDirectory, dataset.DecodedSHA256, dataset.NumImages, ...
    finalInternal.recordedProfile(dataset));
assert(numel(run.Partition.SampleToFold) == data.SampleCount, ...
    'genderRecognition:DemoArtifactMismatch', ...
    'The %s run has inconsistent sample-count and outer-fold metadata (%s).', name, run.OutputDirectory);
end

function data = identity(name, path, digest, sampleCount, profile)
assert(isSHA256(digest) && isnumeric(sampleCount) && isscalar(sampleCount) && ...
    isfinite(sampleCount) && sampleCount > 0 && sampleCount == fix(sampleCount), ...
    'genderRecognition:DemoProvenanceUnavailable', ...
    'Compatibility could not be established. The %s lacks a valid dataset fingerprint or sample count (%s).', ...
    name, path);
data = struct('Name', name, 'Path', path, 'Digest', string(digest), ...
    'SampleCount', sampleCount, 'Synthetic', profile == "synthetic", 'TrainingProfile',profile);
end

function compareIdentity(a, b)
% Both digests come from fingerprintDecodedDataset, over ordered filenames and decoded pixels.
assert(finalInternal.recordedProfile(a) == finalInternal.recordedProfile(b) && a.SampleCount == b.SampleCount && strcmpi(a.Digest, b.Digest), ...
    'genderRecognition:DemoArtifactMismatch', ...
    ['The %s (%s) and %s (%s) differ in training dataset identity, sample count, or data scope. ' ...
    'Choose compatible runs or inspect them separately with CVMode or the models action.'], ...
    a.Name, a.Path, b.Name, b.Path);
end

function verifySelection(final, nested, hasNested, verbose)
source = final.Selection;
if any(source == ["documented-issue-11-handoff", "synthetic-fixture-with-documented-configurations"])
    if verbose
        fprintf('Configuration selection uses documented settings. No recommendation file is linked in the bundle.\n');
    end
    return
end
assert(source == "verified-issue-11-full-training-selection", ...
    'genderRecognition:DemoProvenanceUnavailable', ...
    'Compatibility could not be established. The final bundle has no recognized selection provenance (%s).', ...
    final.OutputDirectory);
if ~hasNested
    if verbose
        fprintf('Nested recommendation linkage could not be checked because no nested run was selected.\n');
    end
    return
end
provenance = final.SelectionProvenance;
recommendation = fullfile(nested.OutputDirectory, "configuration-recommendations.json");
assert(all(isfield(provenance, {'RecommendationFileSHA256','SelectionFolds','SelectionSeed'})) && ...
    isSHA256(provenance.RecommendationFileSHA256) && isfile(recommendation) && ...
    isfield(nested.Config, 'Search') && ...
    all(isfield(nested.Config.Search, {'RecommendFinal','NumFolds','RandomSeed'})) && ...
    isfield(nested.Metadata, 'FinalSelectionStatus'), ...
    'genderRecognition:DemoProvenanceUnavailable', ...
    ['Compatibility could not be established. The nested CV (%s) or final bundle (%s) ' ...
    'lacks saved recommendation provenance.'], nested.OutputDirectory, final.OutputDirectory);
search = nested.Config.Search;
assert(string(nested.Metadata.FinalSelectionStatus) == "complete" && search.RecommendFinal && ...
    search.NumFolds == provenance.SelectionFolds && search.RandomSeed == provenance.SelectionSeed && ...
    strcmpi(finalInternal.checksum(recommendation, true), provenance.RecommendationFileSHA256), ...
    'genderRecognition:DemoArtifactMismatch', ...
    'The nested CV recommendation (%s) does not match the verified handoff for the final bundle (%s).', ...
    nested.OutputDirectory, final.OutputDirectory);
assert(isequaln(jsondecode(fileread(recommendation)), final.Configurations), ...
    'genderRecognition:DemoArtifactMismatch', ...
    'The nested CV recommendation and frozen model settings differ (%s, %s).', ...
    nested.OutputDirectory, final.OutputDirectory);
if verbose
    fprintf('The nested recommendation file matches the final model handoff.\n');
end
end

function valid = isSHA256(value)
valid = ischar(value) && isrow(value) && ~isempty(regexp(value, '^[a-fA-F0-9]{64}$', 'once'));
end
