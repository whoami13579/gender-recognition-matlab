classdef TestFinalWorkflow < matlab.unittest.TestCase
    properties
        Work
        Training
        Testing
        Run
    end

    methods (TestClassSetup)
        function trainOnce(testCase)
            fixture = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            testCase.Work = string(fixture.Folder);
            testCase.Training = fullfile(testCase.Work, "train-fixture");
            testCase.Testing = fullfile(testCase.Work, "holdout-fixture");
            writeFixture(testCase.Training, 12, 101);
            writeFixture(testCase.Testing, 4, 202);
            testCase.Run = run_final_training(testCase.Training, ...
                OutputDirectory=testCase.Work, Synthetic=true, Benchmark=quickBenchmark());
        end
    end

    methods (Test)
        function evaluatesArbitraryAndSingleClassBatches(testCase)
            for n = [1 10 50 100 200 1001]
                path = fullfile(testCase.Work, "arbitrary-" + n);
                positives = floor(n/5);
                writeTestingFixture(path, n, positives);
                run = run_independent_testing(testCase.Run.OutputDirectory, path, ...
                    EvaluationMode="general", GeneratePlots=false);
                testCase.assertEqual(run.Status, "complete", run.Reason);
                [records, metadata, dataset] = loadIndependentTestRun(run.OutputDirectory);
                testCase.verifyEqual(metadata.BatchSize, n);
                testCase.verifyFalse(metadata.OfficialEvaluation);
                testCase.verifyEqual(string(metadata.EvaluationMode), "general");
                testCase.verifyEqual([records.EvaluationStage], repmat("general-evaluation", 1, numel(records)));
                testCase.verifyEqual(dataset.Integrity.ClassCounts(:), [n-positives; positives]);
                testCase.verifyEqual(dataset.Integrity.NumInvalidEntries, 0);
                testCase.verifyEqual(height(dataset.Samples), n);
                csv = readtable(fullfile(run.OutputDirectory, "individual-predictions.csv"), VariableNamingRule="preserve");
                testCase.verifyEqual(height(csv), n);
                for record = records.'
                    testCase.verifyEqual(sum(record.ConfusionMatrix, 'all'), n);
                    testCase.verifyEqual(record.ROC.Valid, positives > 0);
                    if positives == 0
                        testCase.verifyTrue(isnan(record.AUC));
                        testCase.verifyEqual(record.ROC.Status, "MissingPositiveClass");
                        testCase.verifyEmpty(record.ROC.FPR);
                    end
                end
            end
        end

        function rejectsEmptyAndReportsMultipleInvalidEntries(testCase)
            path = fullfile(testCase.Work, "empty-test");
            mkdir(path);
            run = run_independent_testing(testCase.Run.OutputDirectory, path, ...
                EvaluationMode="general", GeneratePlots=false);
            testCase.verifyEqual(run.ErrorID, "genderRecognition:EmptyDataset");
            testCase.verifyEmpty(run.Records);
            writelines("corrupt image", fullfile(path, "man_1_1.png"));
            imwrite(uint8(magic(8)), fullfile(path, "missing_label.png"));
            run = run_independent_testing(testCase.Run.OutputDirectory, path, ...
                EvaluationMode="general", GeneratePlots=false);
            testCase.verifyEqual(run.Status, "incomplete");
            testCase.verifyEmpty(run.Records);
            testCase.verifyTrue(all(contains(run.Reason, "man_1_1.png") & contains(run.Reason, "missing_label.png")));
            integrity = readJSON(run.OutputDirectory, "dataset-integrity.json");
            testCase.verifyEqual(integrity.NumInvalidEntries, 2);
            testCase.verifyEqual(integrity.NumImages, 2);
        end

        function refusesChangedDatasetAndCorruptSavedPredictions(testCase)
            path = fullfile(testCase.Work, "changed-holdout");
            writeTestingFixture(path, 2, 1);
            bundle = testCase.Run.OutputDirectory;
            initial = run_independent_testing(bundle, path, EvaluationMode="general", GeneratePlots=false);
            testCase.assertEqual(initial.Status, "complete", initial.Reason);
            [~, metadata] = loadIndependentTestRun(initial.OutputDirectory);
            imwrite(uint8(magic(8)), fullfile(path, "man_1_1.png"));
            changed = run_independent_testing(bundle, path, EvaluationMode="general", ...
                GeneratePlots=false, ExpectedDatasetSHA256=metadata.DatasetSHA256);
            testCase.verifyEqual(changed.ErrorID, "genderRecognition:TestingDatasetChanged");
            testCase.verifyEmpty(changed.Records);
            fresh = run_independent_testing(bundle, path, EvaluationMode="general", GeneratePlots=false);
            testCase.assertEqual(fresh.Status, "complete", fresh.Reason);
            [~, updated] = loadIndependentTestRun(fresh.OutputDirectory);
            testCase.verifyNotEqual(updated.DatasetSHA256, metadata.DatasetSHA256);
            testCase.verifyNotEqual(fresh.OutputDirectory, initial.OutputDirectory);
            writelines("tampered", fullfile(fresh.OutputDirectory, "predictions.mat"));
            testCase.verifyError(@() loadIndependentTestRun(fresh.OutputDirectory), 'genderRecognition:FinalArtifactInvalid');
            loadIndependentTestRun(initial.OutputDirectory);
        end

        function exportsAndRestoresOfflineTestingArtifacts(testCase)
            testing = fullfile(testCase.Work, "export-holdout");
            output = fullfile(testCase.Work, "managed-testing");
            writeTestingFixture(testing, 1, 1);
            run = run_independent_testing(testCase.Run.OutputDirectory, testing, EvaluationMode="retrospective", ...
                OutputDirectory=fullfile(output, "retrospective-validation"), GeneratePlots=false);
            testCase.assertEqual(run.Status, "complete", run.Reason);
            movefile(testing, testing + "-offline");
            [records, metadata, dataset] = loadIndependentTestRun(run.OutputDirectory);
            roc = [records.ROC];
            testCase.verifyFalse(any([roc.Valid]));
            testCase.verifyEqual(records(1).ROC.Status, "MissingNegativeClass");
            testCase.verifyEqual(string(metadata.EvaluationMode), "retrospective");
            testCase.verifyEqual(dataset.Samples.Filename, "woman_1_1.png");
            figures = fullfile(output, "figures-testing", "independent");
            exportTestingRun(run.OutputDirectory, figures);
            for name = ["test-roc.png", "accuracy-auc.pdf", "individual-predictions.csv", ...
                    "evaluation-summary.csv", "test-metadata.json", "evaluation-results.json"]
                testCase.verifyTrue(isfile(fullfile(figures, name)), name);
            end
            archived = reset_results("archive", OutputDirectory=output, Confirmation="ARCHIVE");
            testCase.verifyTrue(archived.Changed);
            testCase.verifyFalse(isfolder(run.OutputDirectory));
            [~, name] = fileparts(archived.Archive);
            restored = reset_results("restore", OutputDirectory=output, Archive=name, Confirmation="RESTORE");
            testCase.verifyTrue(restored.Changed);
            [~, ~, recovered] = loadIndependentTestRun(run.OutputDirectory);
            testCase.verifyEqual(recovered.Predictions, dataset.Predictions);
        end

        function legacyAttemptStillLoadsOffline(testCase)
            bundle = testCase.Run.OutputDirectory;
            run = run_independent_testing(bundle, testCase.Testing, GeneratePlots=false);
            testCase.assertEqual(run.Status, "complete", run.Reason);
            directory = fullfile(testCase.Work, "legacy-attempt");
            copyfile(run.OutputDirectory, directory);
            metadata = readJSON(directory, "test-metadata.json");
            metadata.SchemaVersion = 1;
            metadata = rmfield(metadata, {'ArtifactSHA256', 'Methods', 'DatasetSHA256', 'EvaluationMode'});
            writelines(jsonencode(metadata), fullfile(directory, "test-metadata.json"));
            path = fullfile(directory, "predictions.mat");
            saved = load(path, 'predictions');
            save(path, '-struct', 'saved');
            [records, legacy, data] = loadIndependentTestRun(directory);
            testCase.verifyEqual(legacy.EvaluationMode, 'official');
            testCase.verifyEqual([records.Method], [run.Records.Method]);
            testCase.verifyEmpty(data.Samples);
            testCase.verifyEqual(data.Predictions, saved.predictions);
        end

        function rendersVariableMethodCounts(testCase)
            run = run_independent_testing(testCase.Run.OutputDirectory, testCase.Testing, GeneratePlots=false);
            testCase.assertEqual(run.Status, "complete", run.Reason);
            for count = [1 3]
                pages = demoPresentation.testingPages(run.Records(1:count), "Synthetic fixture");
                testCase.verifyEqual(height(pages(1).Table), count);
                testCase.verifyEqual(height(pages(4).Table), count);
                testCase.verifyGreaterThanOrEqual(prod(pages(4).Shape), count);
                dataset = load(fullfile(run.OutputDirectory, "predictions.mat"));
                rows = testingPredictionTable(dataset.predictions(1:count), dataset.samples.Filename);
                testCase.verifyEqual(width(rows), 4 + 3*count);
                demoPresentation.exportPage(pages(5), testCase.Work, "timing-" + count);
                testCase.verifyTrue(isfile(fullfile(testCase.Work, "timing-" + count + ".pdf")));
            end
        end

        function allMethodsUseCompleteDataset(testCase)
            run = testCase.Run;
            testCase.verifyEqual(run.Status, "complete");
            testCase.verifyEqual(run.Summary.NumTrainingSamples, 24 * ones(4, 1));
            testCase.verifyEqual(run.Summary.NumFeatures.', [10 1 20 1]);
            testCase.verifyEqual(run.Summary.NumProjectionParameters.', [45056 8192 86016 8192]);
            testCase.verifyEqual(run.Summary.NumNormalizationParameters.', [0 0 40 2]);
            testCase.verifyEqual(run.Summary.NumClassifierParameters.', [131 4 353 25]);
            testCase.verifyEqual(run.Summary.CombinedParameterCount.', [45187 8196 86409 8219]);
            metadata = readJSON(run.OutputDirectory, "training-metadata.json");
            testCase.verifyEqual(string(metadata.InitialIndependentTestStatus), "pending");
            testCase.verifyFalse(isfolder(fullfile(run.OutputDirectory, "independent-test")) && ...
                isfile(fullfile(run.OutputDirectory, "independent-test", "evaluation-results.json")));
        end

        function persistenceAndReproducibility(testCase)
            state = rng;
            first = loadFinalModels(testCase.Run.OutputDirectory);
            repeat = run_final_training(testCase.Training, OutputDirectory=testCase.Work, ...
                Synthetic=true, Benchmark=quickBenchmark());
            second = loadFinalModels(repeat.OutputDirectory);
            testCase.verifyNotEqual(repeat.OutputDirectory, testCase.Run.OutputDirectory);
            testCase.verifyEqual(first, second);
            testCase.verifyEqual(rng, state);
            checks = testCase.Run.Verification;
            testCase.verifyTrue(all([checks.FittedStateEqual] & [checks.LabelsEqual] & ...
                [checks.ScoresExactlyEqual] & [checks.ScoreOrderEqual] & [checks.RNGUnchanged]));
            testCase.verifyEqual([checks.MaxAbsoluteDifference], zeros(1, 4));
            testCase.verifyEqual([checks.MaxRelativeDifference], zeros(1, 4));
            [holdout, ~] = loadDataset(testCase.Testing);
            for k = 1:4
                path = fullfile(testCase.Work, first(k).Method + "-standalone.mat");
                savePipelineModel(first(k), path);
                info = whos('-file', path);
                testCase.verifyEqual({info.name}, {'artifact'});
                model = loadPipelineModel(path);
                testCase.verifyEqual(model, first(k));
                [labels, scores] = predictPipeline(model, holdout);
                testCase.verifyEqual(labels, double(scores > 0));
                testCase.verifyError(@() savePipelineModel(model, path), 'genderRecognition:FinalExportExists');
            end
        end

        function metricsExportAndReconstruction(testCase)
            state = rng;
            result = run_independent_testing(testCase.Run.OutputDirectory, testCase.Testing);
            metadata = readJSON(result.OutputDirectory, "test-metadata.json");
            testCase.assertEqual(result.Status, "complete", result.Reason);
            testCase.verifyEqual(rng, state);
            testCase.verifyFalse(metadata.OfficialEvaluation);
            testCase.verifyLessThanOrEqual(string(metadata.FrozenUTC), string(metadata.TrainingCompletedUTC));
            testCase.verifyLessThanOrEqual(string(metadata.TrainingCompletedUTC), string(metadata.BundleVerifiedUTC));
            testCase.verifyLessThanOrEqual(string(metadata.BundleVerifiedUTC), string(metadata.DatasetLoadStartedUTC));
            testCase.verifyEqual(numel(result.Records), 4);
            restored = loadEvaluationResults(fullfile(result.OutputDirectory, "evaluation-results.json"));
            predictions = load(fullfile(result.OutputDirectory, "predictions.mat"));
            for k = 1:4
                record = result.Records(k);
                local = predictions.predictions(k);
                y = local.Labels;
                scores = local.Scores;
                neg = scores(y == 0).';
                pos = scores(y == 1);
                referenceAUC = mean((pos > neg) + 0.5 * (pos == neg), 'all');
                testCase.verifyGreaterThan(numel(unique(scores)), 2);
                testCase.verifyEqual(record.EvaluationStage, "synthetic");
                testCase.verifyEmpty(record.FoldNumber);
                testCase.verifyEqual(record.ConfusionMatrix, accumarray([y local.Predictions] + 1, 1, [2 2]));
                testCase.verifyEqual(record.Accuracy, mean(y == local.Predictions));
                testCase.verifyEqual(record.ROC.FPR, ...
                    mean(neg >= record.ROC.Thresholds(:), 2));
                testCase.verifyEqual(record.ROC.TPR, ...
                    mean(pos.' >= record.ROC.Thresholds(:), 2));
                testCase.verifyEqual(record.AUC, referenceAUC, 'AbsTol', eps);
                testCase.verifyEqual(record.Timing.Inference.Pipeline.BatchSize, 8);
                testCase.verifyEqual(record.Timing.Inference.Classifier.SecondsPerSample, ...
                    record.Timing.Inference.Classifier.MedianSeconds / 8);
                testCase.verifyEqual(restored(k).ROC, record.ROC, 'RelTol', 4 * eps);
            end
            figures = fullfile(testCase.Work, "reconstructed");
            plotIndependentTestRun(result.OutputDirectory, figures);
            for name = ["test-roc", "accuracy-auc", "computational-cost"]
                testCase.verifyTrue(isfile(fullfile(figures, name + ".png")));
                testCase.verifyTrue(isfile(fullfile(figures, name + ".pdf")));
            end
            values = struct('MeanAccuracy', [0.75 0.8 0.9 0.8], 'MeanAUC', [0.8 0.9 0.95 0.9]);
            comparison = struct('Baseline', values, 'Nested', values);
            plotIndependentTestFigures(restored, comparison, fullfile(testCase.Work, "comparison"), true);
            testCase.verifyTrue(isfile(fullfile(testCase.Work, "comparison", "cross-validation-vs-independent.pdf")));
        end

        function testChangesNeverChangeTheFrozenModels(testCase)
            first = loadFinalModels(testCase.Run.OutputDirectory);
            [images, ~] = loadDataset(testCase.Testing);
            switched = fullfile(testCase.Work, "switched");
            mkdir(switched);
            % Swap both labels and the two class blocks in filename order.
            for k = 1:4
                imwrite(images{k + 4}, fullfile(switched, sprintf('man_%02d_01.png', k)));
                imwrite(images{k}, fullfile(switched, sprintf('woman_%02d_01.png', k)));
            end
            changed = fullfile(testCase.Work, "changed");
            writeFixture(changed, 4, 303);
            original = run_independent_testing(testCase.Run.OutputDirectory, testCase.Testing, GeneratePlots=false);
            again = run_independent_testing(testCase.Run.OutputDirectory, testCase.Testing, GeneratePlots=false);
            swapped = run_independent_testing(testCase.Run.OutputDirectory, switched, GeneratePlots=false);
            replaced = run_independent_testing(testCase.Run.OutputDirectory, changed, GeneratePlots=false);
            for result = [original again swapped replaced]
                testCase.assertEqual(result.Status, "complete", result.Reason);
            end
            a = load(fullfile(original.OutputDirectory, "predictions.mat"));
            b = load(fullfile(swapped.OutputDirectory, "predictions.mat"));
            c = load(fullfile(again.OutputDirectory, "predictions.mat"));
            d = load(fullfile(replaced.OutputDirectory, "predictions.mat"));
            testCase.verifyEqual(a.predictions, c.predictions);
            order = [5:8 1:4];
            for k = 1:4
                testCase.verifyEqual(b.predictions(k).Predictions, a.predictions(k).Predictions(order));
                testCase.verifyEqual(b.predictions(k).Scores, a.predictions(k).Scores(order), 'RelTol', 8 * eps);
                testCase.verifyNotEqual(d.predictions(k).Scores, a.predictions(k).Scores);
            end
            testCase.verifyEqual(loadFinalModels(testCase.Run.OutputDirectory), first);
        end

        function retrospectiveAttemptKeepsItsScope(testCase)
            path = testCase.Run.OutputDirectory;
            result = run_independent_testing(path, testCase.Testing, ...
                EvaluationMode="retrospective", GeneratePlots=false);
            testCase.assertEqual(result.Status, "complete", result.Reason);
            testCase.verifyEqual(string(fileparts(result.OutputDirectory)), ...
                fullfile(path, "retrospective-validation"));
            [records, metadata] = loadIndependentTestRun(result.OutputDirectory);
            testCase.verifyFalse(metadata.OfficialEvaluation);
            testCase.verifyEqual(metadata.BatchSize, 8);
            testCase.verifyEqual([records.EvaluationStage], repmat("retrospective-validation", 1, 4));
            demo = run_demo("independent-status", FinalRun=path, ...
                IndependentAttempt=result.OutputDirectory, Synthetic=true, ShowFigures=false, Verbosity="summary");
            testCase.verifyEqual(demo.Independent.Context, "Retrospective held-out validation");

            copy = fullfile(testCase.Work, "retrospective-copy-of-training");
            copyfile(testCase.Training, copy);
            duplicate = run_independent_testing(path, copy, EvaluationMode="retrospective");
            testCase.verifyEqual(duplicate.Status, "blocked");
        end

        function explicitRecommendationsUseTheirOwnPartition(testCase)
            candidates = struct('pca_bayes', {{}}, 'lda_bayes', {{}}, ...
                'pca_mlp', {{}}, 'lda_mlp', {{}});
            config = struct('Mode', "nested", 'OutputDirectory', testCase.Work, ...
                'GeneratePlots', false, 'Benchmark', quickBenchmark(), ...
                'Pipeline', struct('PCA', struct('NumComponents', 2), 'MLP', struct('MaxEpochs', 2)), ...
                'Search', struct('Candidates', candidates));
            config.TrainingProfile = "synthetic";
            nested = run_cross_validation(testCase.Training, config);
            testCase.assertEqual(nested.Status, "complete");
            config.Mode = "baseline";
            baseline = run_cross_validation(testCase.Training, config);
            options = struct('Synthetic', true, 'RequireRecommendations', true, ...
                'NestedRun', nested.OutputDirectory, 'BaselineRun', baseline.OutputDirectory);
            digest = nested.Metadata.Dataset.DecodedSHA256;
            [rows, provenance] = finalInternal.resolveRecommendations(options, digest);
            testCase.verifyEqual(rows(1).Configuration.PCA.NumComponents, 2);
            testCase.verifyEqual(rows(3).Configuration.MLP.MaxEpochs, 2);
            testCase.verifyEqual(provenance.RecommendationFileSHA256, finalInternal.checksum( ...
                fullfile(nested.OutputDirectory, "configuration-recommendations.json"), true));

            path = fullfile(nested.OutputDirectory, "configuration-recommendations.json");
            rows(1).Configuration.PCA.NumComponents = 3;
            writelines(jsonencode(rows), path);
            testCase.verifyError(@() finalInternal.resolveRecommendations(options, digest), ...
                'genderRecognition:InvalidRecommendation');
            delete(path);
            testCase.verifyError(@() finalInternal.resolveRecommendations(options, digest), ...
                'genderRecognition:InvalidRecommendation');
        end

        function missingBlockedAndIncompleteAreExplicit(testCase)
            path = testCase.Run.OutputDirectory;
            missing = run_independent_testing(path, fullfile(testCase.Work, "missing"));
            testCase.verifyEqual(missing.Status, "unavailable");
            same = run_independent_testing(path, fullfile(testCase.Training, ".", "..", "train-fixture"));
            testCase.verifyEqual(same.Status, "blocked");
            copy = fullfile(testCase.Work, "copy-of-training");
            copyfile(testCase.Training, copy);
            duplicate = run_independent_testing(path, copy);
            testCase.verifyEqual(duplicate.Status, "blocked");
            integrity = readJSON(duplicate.OutputDirectory, "dataset-integrity.json");
            testCase.verifyEqual(integrity.TestImagesWithTrainingMatch, 24);
            invalid = fullfile(testCase.Work, "invalid");
            mkdir(invalid);
            writelines("invalid", fullfile(invalid, "invalid.png"));
            partial = run_independent_testing(path, invalid);
            testCase.verifyEqual(partial.Status, "incomplete");
            testCase.verifyEqual(partial.ErrorID, "genderRecognition:InvalidFilename");
            testCase.verifyEqual(string(readJSON(partial.OutputDirectory, "test-metadata.json").Status), "incomplete");
            testCase.verifyError(@() plotIndependentTestRun(partial.OutputDirectory, testCase.Work), ...
                'genderRecognition:IncompleteIndependentTest');
        end

        function corruptBundleFailsBeforeOpeningTestData(testCase)
            corrupt = fullfile(testCase.Work, "corrupt-bundle");
            copyfile(testCase.Run.OutputDirectory, corrupt);
            writelines("bad model", fullfile(corrupt, "models", "lda-mlp.mat"));
            testCase.verifyError(@() run_independent_testing(corrupt, testCase.Testing), ...
                'genderRecognition:FinalArtifactInvalid');
            incomplete = fullfile(testCase.Work, "training.incomplete");
            mkdir(incomplete);
            testCase.verifyError(@() run_independent_testing(incomplete, testCase.Testing), ...
                'genderRecognition:FinalArtifactInvalid');
        end

        function unsupportedMissingAndMalformedArtifacts(testCase)
            missing = fullfile(testCase.Work, "absent.mat");
            testCase.verifyError(@() loadPipelineModel(missing), 'genderRecognition:MissingPipelineArtifact');
            corrupt = fullfile(testCase.Work, "corrupt.mat");
            writelines("invalid MAT", corrupt);
            testCase.verifyError(@() loadPipelineModel(corrupt), 'genderRecognition:InvalidPipelineArtifact');
            pipeline = loadFinalModels(testCase.Run.OutputDirectory);
            artifact = struct('ModelFormatVersion', 2, 'Pipeline', pipeline(1));
            incompatible = fullfile(testCase.Work, "incompatible.mat");
            save(incompatible, 'artifact');
            testCase.verifyError(@() loadPipelineModel(incompatible), 'genderRecognition:UnsupportedPipelineVersion');
            artifact.ModelFormatVersion = 1;
            artifact.Pipeline.Classifier.NumFeatures = 2;
            malformed = fullfile(testCase.Work, "invalid-shape.mat");
            save(malformed, 'artifact');
            testCase.verifyError(@() loadPipelineModel(malformed), 'genderRecognition:InvalidPipelineArtifact');
        end
    end
end

function options = quickBenchmark
options = struct('WarmupRuns', 0, 'NumRepeats', 1);
end

function value = readJSON(directory, filename)
value = jsondecode(fileread(fullfile(directory, filename)));
end

function writeFixture(path, perClass, seed)
mkdir(path);
stream = RandStream('mt19937ar', 'Seed', seed);
for label = 0:1
    classes = ["man", "woman"];
    for subject = 1:perClass
        pixels = uint8(randi(stream, [0 200], 16, 16));
        pixels(1:4, 1:4) = pixels(1:4, 1:4) + uint8(50 * label);
        imwrite(pixels, fullfile(path, sprintf('%s_%02d_01.png', classes(label + 1), subject)));
    end
end
end

function writeTestingFixture(path, count, positives)
mkdir(path);
stream = RandStream('mt19937ar', 'Seed', 403 + count);
for k = 1:count
    label = "man";
    if k > count - positives
        label = "woman";
    end
    pixels = uint8(randi(stream, [0 255], 12, 14));
    imwrite(pixels, fullfile(path, label + "_" + k + "_1.png"));
end
end
