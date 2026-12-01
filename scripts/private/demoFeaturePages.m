function pages = demoFeaturePages(model, pipelines, options)
% Prefer matching descriptive diagnostics and fall back to frozen projections.
defaults = defaultPipelineConfig();
identity = struct('Digest', model.TrainingDecodedSHA256, 'SampleCount', model.NumTrainingSamples, ...
    'Preprocessing', defaults.Preprocessing);
[pca, pcaReason] = demoPresentation.diagnosticStore("load", options.OutputDirectory, "pca", identity);
[lda, ldaReason] = demoPresentation.diagnosticStore("load", options.OutputDirectory, "lda", identity);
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
            "Frozen " + name + " | full-training fit", [], []);
        data.Revision = model.Revision;
    end
end
