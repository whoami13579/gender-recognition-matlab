function [rows, provenance, outerAssignment, comparison] = resolveRecommendations(options, fingerprint)
rows = finalInternal.documentedConfigurations();
rule = "Highest mean inner AUC, then mean inner accuracy within 1e-12 of each maximum; " + ...
    "then fewest mean combined parameters; then earliest candidate.";
provenance = struct('Source', "documented-issue-11-handoff", 'Issue', 11, 'PullRequest', 22, ...
    'SelectionFolds', 4, 'SelectionSeed', 42, 'SelectionRule', rule, ...
    'ExperimentRevision', "", 'RecommendationFileSHA256', "");
outerAssignment = [];
empty = struct('SourceRevision', "", 'NumFolds', [], 'MeanAccuracy', [], 'StdAccuracy', [], ...
    'MeanAUC', [], 'StdAUC', []);
comparison = struct('Baseline', empty, 'Nested', empty);
requireRecommendations = isfield(options, 'RequireRecommendations') && options.RequireRecommendations;
general = isfield(options,'TrainingProfile') && options.TrainingProfile == "general";
if general
    requireRecommendations = true;
end
if requireRecommendations
    assert(strlength(options.NestedRun) > 0 && strlength(options.BaselineRun) > 0, ...
        'genderRecognition:InvalidRecommendation', 'Run matching baseline and nested CV first. Supply both paths or use Option 16.');
end
if options.Synthetic && ~requireRecommendations
    provenance.Source = "synthetic-fixture-with-documented-configurations";
    for mode = ["Baseline", "Nested"]
        path = options.(mode + "Run");
        if strlength(path) > 0
            run = checkedRun(finalInternal.resolvePath(path), lower(mode), fingerprint, true);
            assert(isempty(outerAssignment) || isequal(outerAssignment(:), run.Partition.SampleToFold(:)), ...
                'genderRecognition:IncompatibleCVRuns', 'Baseline and nested outer partitions differ.');
            outerAssignment = run.Partition.SampleToFold;
            comparison.(mode) = aggregateCV(run);
        end
    end
    if ~isempty(outerAssignment)
        comparison.OuterAssignment = outerAssignment;
    end
    return
end
nestedPath = findRun(options.NestedRun, "nested", fingerprint, [], "");
if strlength(nestedPath) > 0
    nested = checkedRun(nestedPath, "nested", fingerprint, options.Synthetic, general);
    if general
        assert(isequal(nested.Partition.SampleToFold(:),options.Outer), ...
            'genderRecognition:InvalidRecommendation','Outer assignment differs from the current dataset.');
    end
    search = nested.Config.Search;
    assert(search.RecommendFinal && search.NumFolds == 4 && search.RandomSeed == 42 && ...
        string(nested.Metadata.FinalSelectionStatus) == "complete", ...
        'genderRecognition:InvalidRecommendation', 'Expected completed four-fold training-only final selection.');
    recommendationPath = fullfile(nestedPath, "configuration-recommendations.json");
    explicit = strlength(options.NestedRun) > 0;
    assert(~explicit || isfile(recommendationPath), ...
        'genderRecognition:InvalidRecommendation', 'The selected nested run lacks saved recommendations.');
    if isfile(recommendationPath)
        candidateRows = jsondecode(fileread(recommendationPath));
        evidence = jsondecode(fileread(fullfile(nestedPath, "hyperparameter-search.json")));
        if general
            assert(isequal(evidence.FinalSearch.Partition.SampleToFold(:),options.Final), ...
                'genderRecognition:InvalidRecommendation','Final selection assignment mismatch.');
        end
        verifySearch(evidence.FinalSearch, candidateRows, rows, rule, ...
            numel(nested.Partition.SampleToFold), ~explicit);
        rows = candidateRows;
        for k = 1:numel(rows)
            rows(k).Configuration.Preprocessing.ImageSize = reshape( ...
                rows(k).Configuration.Preprocessing.ImageSize, 1, []);
        end
        provenance.Source = "verified-issue-11-full-training-selection";
        provenance.ExperimentRevision = string(nested.Metadata.RepositoryCommit);
        provenance.RecommendationFileSHA256 = finalInternal.checksum(recommendationPath, true);
    end
    comparison.Nested = aggregateCV(nested);
    outerAssignment = nested.Partition.SampleToFold;
end
baselinePath = findRun(options.BaselineRun, "baseline", fingerprint, outerAssignment, ...
    comparison.Nested.SourceRevision);
if strlength(baselinePath) > 0
    baseline = checkedRun(baselinePath, "baseline", fingerprint, options.Synthetic, general);
    assert(isempty(outerAssignment) || isequal(outerAssignment(:), baseline.Partition.SampleToFold(:)), ...
        'genderRecognition:IncompatibleCVRuns', 'Baseline and nested outer partitions differ.');
    if general
        for field = ["TrainingProfile","AdaptivePCA","Pipeline","Partition","Search","Benchmark"]
            assert(isequaln(baseline.Config.(field),nested.Config.(field)), ...
                'genderRecognition:InvalidRecommendation','Baseline and nested %s differ.',field);
        end
    end
    outerAssignment = baseline.Partition.SampleToFold;
    comparison.Baseline = aggregateCV(baseline);
end
if ~isempty(outerAssignment)
    comparison.OuterAssignment = outerAssignment;
end
end

function directory = findRun(explicit, mode, fingerprint, assignment, revision)
directory = string(explicit);
if strlength(directory) > 0
    directory = finalInternal.resolvePath(directory);
    return
end
parent = fullfile(finalInternal.root(), "results", "cross-validation", mode);
entries = dir(fullfile(parent, 'run-*'));
for entry = reshape(entries, 1, [])
    candidate = string(fullfile(entry.folder, entry.name));
    metadataPath = fullfile(candidate, "experiment-metadata.json");
    if ~entry.isdir || endsWith(entry.name, '.incomplete') || ~isfile(metadataPath)
        continue
    end
    metadata = jsondecode(fileread(metadataPath));
    if isfield(metadata.Dataset,'TrainingProfile') && ~strcmp(metadata.Dataset.TrainingProfile,'official')
        continue
    end
    if string(metadata.Mode) ~= mode || string(metadata.Status) ~= "complete" || ...
            string(metadata.Dataset.DecodedSHA256) ~= fingerprint || ...
            (mode == "nested" && string(metadata.FinalSelectionStatus) ~= "complete") || ...
            (strlength(revision) > 0 && string(metadata.RepositoryCommit) ~= revision)
        continue
    end
    if ~isempty(assignment)
        folds = jsondecode(fileread(fullfile(candidate, "folds.json")));
        if ~isequal(folds.Partition.SampleToFold(:), assignment(:))
            continue
        end
    end
    assert(strlength(directory) == 0, 'genderRecognition:AmbiguousCVRun', ...
        'Multiple completed %s runs match. Specify the intended run explicitly.', mode);
    directory = candidate;
end
end

function run = checkedRun(directory, mode, fingerprint, synthetic, general)
if nargin < 5
    general = false;
end
if nargin < 4
    synthetic = false;
end
run = loadCrossValidationRun(directory);
assert(string(run.Metadata.Dataset.DecodedSHA256) == fingerprint, ...
    'genderRecognition:TrainingFingerprintMismatch', 'Cross-validation and training decoded fingerprints differ.');
expected = "official";
if synthetic
    expected = "synthetic";
elseif general
    expected = "general";
end
assert(string(run.Config.Mode) == mode && run.Status == "complete" && ...
    isequal(run.Methods, ["pca-bayes", "lda-bayes", "pca-mlp", "lda-mlp"]) && ...
    finalInternal.recordedProfile(run.Metadata.Dataset) == expected && numel(run.Folds) == 5 && ...
    (synthetic || numel(run.Partition.SampleToFold) == run.Metadata.Dataset.NumImages) && ...
    run.Partition.GroupBySubject && run.Partition.Stratified && ...
    isequal(sort(unique(run.Partition.SampleToFold(:))).', 1:5) && ...
    isequal(run.Partition.SubjectOverlapCounts(:), zeros(5, 1)), ...
    'genderRecognition:InvalidRecommendation', 'Expected a complete Issue #11 experiment.');
end

function verifySearch(search, rows, documented, rule, sampleCount, requireDocumented)
sameConfig = @(a, b) isequal(jsondecode(jsonencode(a)), jsondecode(jsonencode(b)));
assignment = search.Partition.SampleToFold(:);
assert(numel(rows) == 4 && numel(search.Selections) == 4 && string(search.Status) == "complete" && ...
    search.Partition.GroupBySubject && search.Partition.Stratified && ...
    search.Partition.NumFolds == 4 && search.Partition.RandomSeed == 42 && ...
    isequal(search.Partition.SubjectOverlapCounts(:), zeros(4, 1)) && numel(search.Folds) == 4 && ...
    numel(assignment) == sampleCount && isequal(unique(assignment).', 1:4), ...
    'genderRecognition:InvalidRecommendation', 'The recorded final selection does not match the documented protocol.');
for fold = 1:4
    training = find(assignment ~= fold);
    validation = find(assignment == fold);
    assert(isequal(search.Folds(fold).TrainIndices(:), training) && ...
        isequal(search.Folds(fold).ValidationIndices(:), validation) && ...
        search.Partition.TrainSampleCounts(fold) == numel(training) && ...
        search.Partition.ValidationSampleCounts(fold) == numel(validation), ...
        'genderRecognition:InvalidRecommendation', 'Final selection fold membership disagrees with its partition.');
end
for k = 1:4
    selection = search.Selections(k);
    candidates = selection.Candidates;
    eligible = find([candidates.Valid]);
    auc = [candidates(eligible).MeanAUC];
    eligible = eligible(max(auc) - auc <= 1e-12);
    accuracy = [candidates(eligible).MeanAccuracy];
    eligible = eligible(max(accuracy) - accuracy <= 1e-12);
    parameters = [candidates(eligible).MeanCombinedParameters];
    eligible = eligible(parameters == min(parameters));
    assert(~isempty(eligible) && isequal(eligible(1), selection.SelectedIndex) && ...
        strcmp(rows(k).Method, documented(k).Method) && strcmp(selection.Method, rows(k).Method) && ...
        strcmp(selection.SelectionRule, rule) && sameConfig(rows(k).Configuration, selection.SelectedConfiguration) && ...
        sameConfig(rows(k).Configuration, candidates(eligible(1)).Configuration) && ...
        (~requireDocumented || sameConfig(rows(k).Configuration, documented(k).Configuration)), ...
        'genderRecognition:InvalidRecommendation', 'The saved training-only recommendation disagrees with its evidence.');
end
end

function aggregate = aggregateCV(run)
summary = run.Summary;
aggregate = struct('SourceRevision', string(run.Metadata.RepositoryCommit), 'NumFolds', numel(run.Folds), ...
    'MeanAccuracy', summary.MeanAccuracy, 'StdAccuracy', summary.StdAccuracy, ...
    'MeanAUC', summary.MeanAUC, 'StdAUC', summary.StdAUC);
end
