function pages = demoFeaturePages(model, pipelines, options)
% Prefer matching descriptive diagnostics and fall back to frozen projections.
defaults = defaultPipelineConfig();
identity = struct('TrainingProfile', options.TrainingProfile, 'Digest', model.TrainingDecodedSHA256, 'SampleCount', model.NumTrainingSamples, ...
    'Preprocessing', defaults.Preprocessing);
if isfield(options, 'DiagnosticDirectory')
    options.OutputDirectory = options.DiagnosticDirectory;
    config = crossValidationConfig(options.SyntheticCVOverrides);
    identity.Preprocessing = config.Pipeline.Preprocessing;
end
[pca, pcaReason] = demoPresentation.diagnosticStore("load", options.OutputDirectory, "pca", identity);
[lda, ldaReason] = demoPresentation.diagnosticStore("load", options.OutputDirectory, "lda", identity);
if isfield(options, 'DiagnosticDirectory')
    assert(~isempty(pca) && ~isempty(lda), 'genderRecognition:PipelineDiagnostic', ...
        'Invalid pipeline diagnostic: %s %s', pcaReason, ldaReason);
end
if isempty(pca)
    pca = frozenProjection(1, "pca", "PCA + Gaussian Bayes");
end
if isempty(lda)
    lda = frozenProjection(2, "lda", "Fisher LDA + Gaussian Bayes");
end
pages = demoPresentation.featurePages(pca, lda, pcaReason + " Run option 3 to save real PCA coordinates.", ...
    ldaReason + " Run option 4 to save one-dimensional LDA coordinates.");

    function data = frozenProjection(k, kind, name)
        data = demoPresentation.projectionData(kind, pipelines(k).Projection, pipelines(k).Preprocessor, ...
            "Frozen " + name + " | " + model.Context, [], []);
        data.Revision = model.Revision;
    end
end
