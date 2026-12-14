function pages = testingPages(records, context, metadata, integrity)
%TESTINGPAGES Build the same aggregate views for the dashboard and figure exports.
arguments
    records struct
    context (1,1) string
    metadata struct = struct()
    integrity struct = struct()
end
methods = [records.Method];
style = demoPresentation.style(methods);
accuracy = 100 * [records.Accuracy].';
auc = [records.AUC].';
correct = [records.NumCorrect].';
batchSize = records(1).NumEvaluationSamples;
incorrect = batchSize - correct;
matrices = reshape([records.ConfusionMatrix], 2, 2, []);
counts = reshape([records.ConfusionMatrix], 4, []).';
[precision, recall, f1] = arrayfun(@(r) classificationRates(r.ConfusionMatrix), records(:));
metrics = table(style.Names.', metric(accuracy, "%.2f"), metric(auc, "%.4f"), ...
    metric(precision, "%.4f"), metric(recall, "%.4f"), metric(f1, "%.4f"), correct, incorrect, ...
    'VariableNames', {'Method','Accuracy (%)','AUC','Precision','Recall','F1-score','Correct','Incorrect'});
confusion = table(style.Names.', counts(:,4), counts(:,1), counts(:,3), counts(:,2), ...
    'VariableNames', {'Method', 'TP', 'TN', 'FP', 'FN'});
[classifierBatch, classifierMean, ~] = arrayfun(@(r) inference(r.Timing.Inference.Classifier), records(:));
[pipelineBatch, pipelineMean, throughput] = arrayfun(@(r) inference(r.Timing.Inference.Pipeline), records(:));
time = table(style.Names.', repmat(batchSize, numel(methods), 1), ...
    metric(classifierBatch, "%.4f"), metric(pipelineBatch, "%.4f"), ...
    metric(classifierMean, "%.4f"), metric(pipelineMean, "%.4f"), metric(throughput, "%.2f"), ...
    'VariableNames', {'Method', 'Images per batch', 'Classifier batch (ms)', 'Pipeline batch (ms)', ...
    'Classifier mean per image (ms)', 'Pipeline mean per image (ms)', 'Pipeline images/s'});
numClasses = sum(records(1).ConfusionMatrix, 2);
source = context + " | " + batchSize + " evaluated images | " + ...
    numClasses(1) + " male / " + numClasses(2) + " female | " + numel(methods) + " evaluated models";
if isfield(metadata, 'Synthetic') && metadata.Synthetic && ~startsWith(context, "Synthetic")
    source = source + " | Synthetic fixture";
end
paths = ["Testing directory: " + value(metadata, "TestingPath"); ...
    "Frozen model revision: " + value(metadata, "TrainingRevision"); ...
    "Evaluation completed UTC: " + value(metadata, "CompletedUTC")];
best = ["Best accuracy: " + bestMetric(accuracy, "%.2f%%", style.ShortNames); ...
    "Best AUC: " + bestMetric(auc, "%.4f", style.ShortNames)];
overview = demoPresentation.page("Overview", [0 0], [], [paths; best], metrics);
aucNote = "ROC and AUC require both ground-truth classes.";
ratesNote = "Female (1) is the positive class. Precision, recall and F1 show N/A when their denominator is zero.";
cols = min(3, ceil(sqrt(numel(methods))));
pages = [overview, ...
    demoPresentation.page("Accuracy and AUC", [1 2], @drawMetrics, [aucNote; ratesNote], metrics), ...
    demoPresentation.page("ROC Curves", [1 1], @drawROC, aucNote), ...
    demoPresentation.page("Confusion Matrices", [ceil(numel(methods)/cols) cols], ...
        @(ax) demoPresentation.confusion(ax, matrices, methods, true), ...
        "Counts and proportions within each actual class. An absent actual class has N/A proportions.", confusion), ...
    demoPresentation.page("Inference Time", [1 1], @drawTiming, ...
        ["Median in-memory batch times. Classifier timing starts with projected features."; ...
        "Full pipeline includes preprocessing, projection, and classification. Mean per image uses the mean batch time."; ...
        "Throughput divides batch size by median pipeline time. Disk reads and model loading are excluded."], time), ...
    demoPresentation.page("Dataset Analysis", [0 0], [], paths, datasetTable(metadata, integrity, numClasses))];
if isfield(metadata,'TrainingStats')
    source = source + " | " + demoPresentation.trainingSummary(metadata.TrainingStats);
end
pages = demoPresentation.withProvenance(pages, context, source);

    function drawMetrics(ax)
        demoPresentation.methodBars(ax(1), accuracy, "Accuracy (%)", [0 100], [], [], methods);
        demoPresentation.methodBars(ax(2), auc, "AUC", [0 1], [], [], methods);
    end

    function drawROC(ax)
        roc = [records.ROC];
        if any([roc.Valid])
            plotROCCurves(records, ax, true);
            grid(ax, 'on');
        else
            demoPresentation.placeholder(ax, "ROC and AUC unavailable. The dataset contains one ground-truth class.");
        end
    end

    function drawTiming(ax)
        demoPresentation.methodBars(ax, [classifierBatch, pipelineBatch], ...
            "Median in-memory inference (ms per batch)", [], ["Classifier", "Full pipeline"], [], methods);
    end
end

function text = metric(values, format)
text = compose(format, values);
text(~isfinite(values)) = "N/A";
end

function text = bestMetric(values, format, names)
text = "N/A";
if any(isfinite(values))
    best = max(values, [], 'omitnan');
    text = compose(format, best) + " (" + strjoin(names(values == best), ", ") + ")";
end
end

function [batchMs, meanMs, throughput] = inference(timing)
batchMs = NaN;
meanMs = NaN;
throughput = NaN;
if ~isempty(timing)
    batchMs = 1000 * timing.MedianSeconds;
    meanMs = 1000 * timing.MeanSecondsPerSample;
    if timing.MedianSeconds > 0
        throughput = timing.BatchSize / timing.MedianSeconds;
    end
end
end

function rows = datasetTable(metadata, integrity, counts)
provenance = "Unavailable in this artifact";
if isfield(metadata, 'SelectionProvenance')
    provenance = string(jsonencode(metadata.SelectionProvenance));
end
eligibility = value(integrity, "OfficialEligibilityReason");
overlap = value(integrity, "OverlapStatus");
status = value(integrity, "Status");
if isfield(integrity, 'TrainingTestDuplicatePairs')
    overlap = value(integrity, "TrainingTestDuplicatePairs") + " exact matching pairs";
    if ~isfield(integrity, 'Status')
        status = "Passed recorded checks (legacy artifact)";
        eligibility = "Use the recorded evaluation mode and official status";
    end
end
shapes = "Unavailable in this artifact";
if isfield(integrity, 'ImageShapes')
    shapes = strjoin(compose("%d × %d × %d", integrity.ImageShapes), ", ");
end
names = ["Evaluation mode"; "Images"; "Male (0)"; "Female (1)"; "Dimensions (H × W × C)"; ...
    "Image format"; "Pixel types"; "Testing fingerprint (SHA-256)"; "Dataset integrity"; ...
    "Invalid entries"; "Duplicate pixel pairs within testing"; "Conflicting label pairs within testing"; ...
    "Overlap with training"; "Shared subject IDs (class qualified)"; "Official evaluation eligibility"; ...
    "Training fingerprint (SHA-256)"; "Frozen model manifest (SHA-256)"; "Training configuration (SHA-256)"; ...
    "Model selection provenance"; "Benchmark settings"; "MATLAB"];
benchmark = "Unavailable in this artifact";
if isfield(metadata, 'Benchmark')
    benchmark = metadata.Benchmark.WarmupRuns + " warm-up runs, " + metadata.Benchmark.NumRepeats + " measured repeats";
end
values = [value(metadata, "EvaluationMode"); string(sum(counts)); ...
    counts(1) + " (" + compose("%.1f%%", 100*counts(1)/sum(counts)) + ")"; ...
    counts(2) + " (" + compose("%.1f%%", 100*counts(2)/sum(counts)) + ")"; shapes; ...
    value(integrity, "ImageFormats"); value(integrity, "PixelTypes"); value(integrity, "DecodedSHA256"); ...
    status; value(integrity, "NumInvalidEntries"); value(integrity, "DuplicateSamplePairs"); ...
    value(integrity, "ConflictingLabelPairs"); overlap; value(integrity, "SharedClassQualifiedSubjectIDs"); eligibility; ...
    value(metadata, "TrainingDatasetSHA256"); value(metadata, "ModelManifestSHA256"); ...
    value(metadata, "TrainingConfigurationSHA256"); provenance; benchmark; value(metadata, "MATLABVersion")];
rows = table(names, values, 'VariableNames', {'Dataset and provenance', 'Value'});
end

function text = value(row, field)
text = "Unavailable in this artifact";
if isfield(row, field)
    text = strjoin(string(row.(field)), ", ");
end
end
