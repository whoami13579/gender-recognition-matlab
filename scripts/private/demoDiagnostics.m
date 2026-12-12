function output = demoDiagnostics(choice, options)
% Execute a requested diagnostic exactly once and present its returned data.
detailed = options.Verbosity ~= "summary";
path = options.TrainingPath;
scope = options.TrainingProfile + " training dataset";
if options.Synthetic
    scope = "Synthetic fixture training dataset";
end
switch choice
    case 1
        fprintf('Analyzing the configured training dataset.\n');
        [output.Dataset, preprocessor] = run_dataset_analysis(path, struct(), detailed);
        output.Dataset.TrainingProfile = options.TrainingProfile;
        fprintf('Training profile: %s\n',options.TrainingProfile);
        pages = demoPresentation.preparationPages(output.Dataset, "dataset", scope);
        showDemoPages("Training dataset", pages, options, ...
            @(parent) demoDatasetPreview(parent, preprocessor, options));
        return
    case 2
        fprintf('Checking the subject-grouped partition.\n');
        output.Partition = run_partition_analysis(path, struct(), detailed);
        pages = demoPresentation.preparationPages(output.Partition, "partition", scope + " | subject-grouped partition");
        showDemoPages("Five-fold partition", pages, options);
        return
    case 3
        fprintf('Fitting PCA for the requested training diagnostic.\n');
        [output.PCA, data] = run_pca_analysis(path, struct(), struct(), [], false, detailed);
    case 4
        fprintf('Fitting Fisher LDA for the requested training diagnostic.\n');
        [output.LDA, data] = run_lda_analysis(path, struct(), struct(), [], detailed);
end
data.TrainingProfile = options.TrainingProfile;
if options.TrainingProfile == "general"
    data.Scope = data.Scope + " | General real training";
elseif options.Synthetic
    data.Scope = data.Scope + " | Synthetic fixture";
end
try
    [data, directory] = demoPresentation.diagnosticStore("save", options.OutputDirectory, data.Kind, data);
    fprintf('Local projection diagnostic: %s\n', directory);
catch cause
    warning('genderRecognition:DemoDiagnosticSave', 'Could not save this optional diagnostic. %s', cause.message);
end
if data.Kind == "pca"
    pages = demoPresentation.featurePages(data, [], "", "");
    showDemoPages("PCA feature analysis", pages, options);
else
    pages = demoPresentation.featurePages([], data, "", "");
    showDemoPages("Fisher LDA feature analysis", pages, options);
end
end
