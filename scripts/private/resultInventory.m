function [runs, unknown] = resultInventory(root, withHashes)
% Recognize the layout written by the experiment exporters.
runs = struct('Path', {}, 'Type', {}, 'State', {}, 'Detail', {}, 'Files', {}, 'Directories', {});
unknown = strings(0, 1);
scan(root, "");

    function scan(parent, relative)
        for item = children(parent)
            name = string(item.name);
            path = string(fullfile(parent, name));
            key = joinPath(relative, name);
            try
                finalInternal.safeArtifactPath(path);
            catch cause
                if strcmp(cause.identifier, 'genderRecognition:UnsafeResultsPath')
                    unknown(end+1, 1) = key + " (" + cause.message + ")";
                    continue
                end
                rethrow(cause)
            end
            kind = "";
            if item.isdir
                kind = resultType(key, path);
            end
            if item.isdir && kind ~= ""
                [files, directories, extras] = inspect(path, kind, "", withHashes);
                generatedStage = ~isempty(regexp(name, '-tp[0-9a-f_]{36}\.incomplete$', 'once'));
                if isempty(extras) && (~isempty(files) || generatedStage)
                    state = "Unverified";
                    if endsWith(name, ".incomplete")
                        state = "Incomplete";
                    end
                    runs(end+1) = struct('Path', key, 'Type', kind, 'State', state, ...
                        'Detail', "", 'Files', files, 'Directories', directories);
                else
                    unknown(end+1, 1) = key;
                    unknown = [unknown; key + "/" + extras(:)];
                end
            elseif item.isdir && ismember(key, ["demo", "cross-validation", ...
                    "cross-validation/baseline", "cross-validation/nested", "final-evaluation", "baseline", "nested", ...
                    "independent-test", "general-evaluation", "retrospective-validation", "diagnostics", "demo/cross-validation", ...
                    "demo/cross-validation/baseline", "demo/cross-validation/nested", ...
                    "demo/final-evaluation", "demo/independent-test", "demo/general-evaluation", ...
                    "demo/retrospective-validation", "demo/diagnostics", "full-pipeline", "demo/full-pipeline"])
                scan(path, key);
            else
                unknown(end+1, 1) = key;
            end
        end
    end
end

function type = resultType(key, path)
key = regexprep(key, '^demo/', '');
type = "";
if key == "cross-validation/comparison"
    type = "CV comparison";
    return
end
rules = ["^(cross-validation/)?baseline/run-", "Baseline"; ...
    "^(cross-validation/)?nested/run-", "Nested"; "^final-evaluation/run-", "Final models"; ...
    "^((independent-test|general-evaluation|retrospective-validation)/)?attempt-", "Independent test"; ...
    "^diagnostics/pca-", "PCA diagnostic"; ...
    "^diagnostics/lda-", "LDA diagnostic"; "^figures-", "Figures"; "^full-pipeline/run-", "Full pipeline"];
for k = 1:size(rules, 1)
    if ~isempty(regexp(key, rules(k, 1) + "[A-Za-z0-9_-]+(\.incomplete)?$", 'once'))
        type = rules(k, 2);
        return
    end
end
if ~isempty(regexp(key, '^run-[A-Za-z0-9_-]+(\.incomplete)?$', 'once')) && ...
        any(isfile(fullfile(path, ["model-manifest.json", "frozen-configurations.json"])))
    type = "Final models";
end
end

function [files, directories, extras] = inspect(parent, kind, relative, withHashes)
files = struct('Path', {}, 'Bytes', {}, 'SHA256', {});
directories = strings(0, 1);
extras = strings(0, 1);
for item = children(parent)
    key = joinPath(relative, string(item.name));
    path = string(fullfile(parent, item.name));
    if ~known(kind, key, item.isdir)
        extras(end+1, 1) = key; %#ok<AGROW>
        continue
    end
    try
        finalInternal.safeArtifactPath(path);
    catch cause
        if strcmp(cause.identifier, 'genderRecognition:UnsafeResultsPath')
            extras(end+1, 1) = key; %#ok<AGROW>
            continue
        end
        rethrow(cause)
    end
    if item.isdir
        [nested, subdirs, other] = inspect(path, kind, key, withHashes);
        files = [files, nested]; %#ok<AGROW>
        directories = [directories; key; subdirs]; %#ok<AGROW>
        extras = [extras; other]; %#ok<AGROW>
    else
        sha = "";
        if withHashes
            sha = finalInternal.checksum(path, true);
        end
        files(end+1) = struct('Path', key, 'Bytes', item.bytes, 'SHA256', sha); %#ok<AGROW>
    end
end
end

function yes = known(kind, key, folder)
% Exact exporter names keep private files out of full reset and deletion.
cv = ["experiment-config.json", "experiment-metadata.json", "folds.json", ...
    "configuration-recommendations.json", "hyperparameter-search.json", "predictions.mat", ...
    "method-summary.csv", "fold-details.csv", "evaluation-results.json", "evaluation-summary.csv"];
attempt = ["test-metadata.json", "dataset-integrity.json", "cv-comparison.json", ...
    "predictions.mat", "evaluation-results.json", "evaluation-summary.csv", "individual-predictions.csv"];
charts = "(accuracy-auc|mean-roc|fold-roc|confusion-matrices|fold-performance|computational-cost|" + ...
    "model-complexity|test-roc|roc|roc-curves|inference-time|cross-validation-vs-independent|" + ...
    "baseline-vs-nested(-roc|-cost)?|verified-experiment-summary|training-dataset|images-by-fold|subjects-by-class-and-fold|" + ...
    "subjects-by-fold|pca-spectrum-and-variance|pca-eigenfaces|pca-class-projections|" + ...
    "fisher-lda-class-projections|model-size-and-complexity|training-time|frozen-model-inference)\.(pdf|png)$";
pattern = "";
names = strings(1, 0);
switch kind
    case {"Baseline", "Nested"}
        names = cv;
        pattern = "^figures/" + charts;
        dirs = "figures";
    case "Final models"
        names = ["model-manifest.json", "training-metadata.json", "frozen-configurations.json", ...
            "dataset-integrity.json", "cv-comparison.json", "persistence-verification.json", ...
            "training-content-index.mat", "training-summary.csv", "models/pca-bayes.mat", ...
            "models/lda-bayes.mat", "models/pca-mlp.mat", "models/lda-mlp.mat"];
        prefix = "(independent-test|general-evaluation|retrospective-validation)/attempt-[A-Za-z0-9_-]+(\.incomplete)?";
        if folder
            pattern = "^" + prefix + "(/figures)?$";
        else
            pattern = "^" + prefix + "/(" + strjoin(replace(attempt, ".", "\."), "|") + "|figures/" + ...
                extractBefore(charts, strlength(charts)) + ")$";
        end
        dirs = ["models", "independent-test", "general-evaluation", "retrospective-validation"];
    case "Independent test"
        names = attempt;
        pattern = "^figures/" + charts;
        dirs = "figures";
    case {"PCA diagnostic", "LDA diagnostic"}
        names = ["diagnostic.json", "projection.mat"];
        dirs = strings(1, 0);
    case "CV comparison"
        names = ["baseline-vs-nested.png", "baseline-vs-nested.pdf"];
        dirs = strings(1, 0);
    case "Full pipeline"
        names = ["pipeline-config.json", "pipeline-manifest.json", "pipeline-summary.json", ...
            "dataset-validation.json", "preparation.mat"];
        dirs = ["features", "features/diagnostics"];
        prefix = "^features/diagnostics/(pca|lda)-[A-Za-z0-9_-]+(\.incomplete)?";
        if folder
            pattern = prefix + "$";
        else
            pattern = prefix + "/(diagnostic\.json|projection\.mat)$";
        end
    case "Figures"
        names = ["nested-search-candidates.png", "nested-search-candidates.pdf", "independent/" + attempt];
        pattern = "^(baseline/|nested/|independent/)?" + charts;
        dirs = ["baseline", "nested", "independent"];
end
if folder && ~ismember(kind, ["Final models", "Full pipeline"])
    pattern = "";
end
yes = (folder && ismember(key, dirs)) || (~folder && ismember(key, names)) || ...
    (pattern ~= "" && ~isempty(regexp(key, pattern, 'once')));
end

function items = children(directory)
items = dir(directory);
items = reshape(items(~ismember({items.name}, {'.', '..'})), 1, []);
end

function key = joinPath(parent, name)
key = name;
if parent ~= ""
    key = parent + "/" + name;
end
end
