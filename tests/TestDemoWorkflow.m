classdef TestDemoWorkflow < matlab.unittest.TestCase
    properties
        Work
        Training
        Testing
        Baseline
        Nested
        Final
        Image
        Output
    end

    methods (TestClassSetup)
        function prepareSyntheticRuns(testCase)
            fixture = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            testCase.Work = string(fixture.Folder);
            testCase.Training = fullfile(testCase.Work, "training");
            testCase.Testing = fullfile(testCase.Work, "holdout");
            testCase.Output = fullfile(testCase.Work, "demo");
            mkdir(testCase.Training);
            mkdir(testCase.Testing);
            [~, ~, ~, config] = cvFixture(testCase.Training);
            config.OutputDirectory = fullfile(testCase.Output, "cross-validation");
            config.ExportResults = true;
            run = run_cross_validation(testCase.Training, config);
            testCase.Baseline = run.OutputDirectory;
            config = nestedConfig(config);
            run = run_cross_validation(testCase.Training, config);
            testCase.Nested = run.OutputDirectory;

            files = dir(fullfile(testCase.Training, '*.png'));
            testCase.Image = string(fullfile(files(1).folder, files(1).name));
            stream = RandStream('mt19937ar', 'Seed', 140);
            for label = ["man", "woman"]
                for idx = 1:3
                    pixels = uint8(randi(stream, [1, 254], 8, 8));
                    imwrite(pixels, fullfile(testCase.Testing, label + "_" + idx + "_1.png"));
                end
            end
            final = run_final_training(testCase.Training, Synthetic=true, ...
                OutputDirectory=fullfile(testCase.Output, "final-evaluation"), ...
                Benchmark=struct('WarmupRuns', 0, 'NumRepeats', 1));
            testCase.Final = final.OutputDirectory;
        end
    end

    methods (Test)
        function ordinaryDiscoveryDoesNotSelectSyntheticModels(testCase)
            config = testCase.options();
            config.Synthetic = false;
            config.ShowFigures = false;
            config.DiscoverDefaultRuns = false;
            [text, result] = scriptedMenu(config,["14","12","0"]);
            testCase.verifyEmpty(fieldnames(result.LastResult));
            testCase.verifyEqual(result.TrainingProfile,"official");
            testCase.verifySubstring(text,"No compatible saved");
        end

        function resultManagementAndDashboardAgreeOnDiagnosticPreprocessing(testCase)
            config = testCase.menuOptions("diagnostic-preprocessing");
            scriptedMenu(config, ["3", "4", "0"]);
            alternate = struct('ImageSize', [4 4]);
            [~, pca] = run_pca_analysis(testCase.Training, struct(), alternate, [], false, false);
            [~, lda] = run_lda_analysis(testCase.Training, struct(), alternate, [], false);
            defaults = defaultPipelineConfig();
            for data = [struct('Projection', pca), struct('Projection', lda)]
                projection = data.Projection;
                projection.Scope = projection.Scope + " | Synthetic fixture";
                [~, alternatePath] = demoPresentation.diagnosticStore("save", config.OutputDirectory, ...
                    projection.Kind, projection);
                identity = struct('Digest', projection.DatasetSHA256, 'SampleCount', projection.NumSamples, ...
                    'Preprocessing', defaults.Preprocessing);
                [loaded, reason] = demoPresentation.diagnosticStore("load", config.OutputDirectory, projection.Kind, identity);
                testCase.assertNotEmpty(loaded, reason);
                testCase.verifyEqual(loaded.Preprocessing, defaults.Preprocessing);
                testCase.verifyNotEqual(loaded.Preprocessing, projection.Preprocessing);
                testCase.verifyTrue(isfolder(alternatePath));
            end
            report = reset_results("clean-incompatible", TrainingPath=testCase.Training, TestingPath=testCase.Testing, ...
                OutputDirectory=config.OutputDirectory, Synthetic=true, Confirmation="ARCHIVE");
            rows = report.Runs([report.Runs.State] == "Incompatible");
            testCase.verifyEqual(sort([rows.Type]), ["LDA diagnostic", "PCA diagnostic"]);
            testCase.verifyTrue(all(contains([rows.Detail], "different preprocessing")));
            testCase.verifyTrue(all(~isfolder(fullfile(config.OutputDirectory, [rows.Path]))));
            kept = report.Runs([report.Runs.State] == "Compatible");
            testCase.verifyNumElements(kept, 2);
            testCase.verifyTrue(all(isfolder(fullfile(config.OutputDirectory, [kept.Path]))));
        end

        function resultCleanupKeepsVerifiedRunsAndOfflineAttempts(testCase)
            fixture = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            output = fullfile(string(fixture.Folder), "clean");
            copyRun(testCase.Output, output);
            [~, baselineName] = fileparts(testCase.Baseline);
            [~, finalName] = fileparts(testCase.Final);
            baseline = fullfile(output, "cross-validation", "baseline", baselineName);
            final = fullfile(output, "final-evaluation", finalName);
            stale = fullfile(output, "cross-validation", "baseline", "run-stale-fixture");
            copyRun(baseline, stale);
            metadataPath = fullfile(stale, "experiment-metadata.json");
            metadata = jsondecode(fileread(metadataPath));
            metadata.Dataset.DecodedSHA256 = repmat('a', 1, 64);
            writelines(jsonencode(metadata), metadataPath);
            saved = run_independent_testing(final, testCase.Testing, GeneratePlots=false, ...
                OutputDirectory=fullfile(output, "independent-test"));
            [~, attemptName] = fileparts(saved.OutputDirectory);
            embedded = fullfile(final, "independent-test", attemptName);
            copyRun(saved.OutputDirectory, embedded);
            missingHoldout = fullfile(string(fixture.Folder), "missing-holdout");
            missingTraining = fullfile(string(fixture.Folder), "missing-training");
            args = {'OutputDirectory', output, 'TestingPath', missingHoldout, 'Synthetic', true};
            unavailable = reset_results("clean-incompatible", args{:}, TrainingPath=missingTraining, ...
                Confirmation="ARCHIVE");
            testCase.verifyFalse(unavailable.Changed);
            testCase.verifyTrue(isfolder(stale));
            report = reset_results("clean-incompatible", args{:}, TrainingPath=testCase.Training, ...
                Confirmation="ARCHIVE");
            testCase.verifyTrue(report.Changed);
            testCase.verifyFalse(isfolder(stale));
            testCase.verifyTrue(isfolder(baseline));
            testCase.verifyTrue(isfolder(final));
            testCase.verifyTrue(isfolder(saved.OutputDirectory));
            testCase.verifyTrue(isfolder(embedded));
            testCase.verifyEqual([report.EmbeddedAttempts.State], "Compatible");
            testCase.verifyEqual(nnz([report.Runs.State] == "Compatible"), 4);
            testCase.verifyEqual(nnz([report.Runs.State] == "Incompatible"), 1);
            testCase.verifyEqual(numel(dir(fullfile(output, "cross-validation", "baseline", "run-*"))), 1);
        end

        function resultMenuRefreshesPinnedSelectionsWithoutStartingExperiments(testCase)
            folder = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            config = testCase.menuOptions("unused");
            config.OutputDirectory = fullfile(string(folder.Folder), "management");
            copyRun(testCase.Output, config.OutputDirectory);
            [~, name] = fileparts(testCase.Baseline);
            config.BaselineRun = fullfile(config.OutputDirectory, "cross-validation", "baseline", name);
            [output, result] = scriptedMenu(config, ["15", "wrong", "1", "3", "", "3", "ARCHIVE", "0", "0"]);
            testCase.verifySubstring(output, "Enter a number from 0 to 5.");
            testCase.verifySubstring(output, "Operation cancelled.");
            testCase.verifySubstring(output, "Verified backup:");
            testCase.verifySubstring(output, "Final Models               : Missing");
            testCase.verifyEqual(result.BaselineRun, "");
            testCase.verifyEmpty(dir(fullfile(config.OutputDirectory, "**", "experiment-metadata.json")));
            testCase.verifyEmpty(dir(fullfile(config.OutputDirectory, "**", "model-manifest.json")));
            [output, restored] = scriptedMenu(config, ["15", "5", "1", "RESTORE", "0", "0"]);
            testCase.verifySubstring(output, "Result management completed.");
            testCase.verifyEqual(restored.BaselineRun, config.BaselineRun);
            testCase.verifyTrue(isfile(fullfile(config.BaselineRun, "experiment-metadata.json")));
        end

        function quickUsesSavedArtifactsAndIsDeterministic(testCase)
            config = testCase.options();
            config.TestingPath = missing; % Path resolution would reject it if accessed.
            config.ImagePath = testCase.Image;
            config.FoldDetails = true;
            args = namedargs2cell(config);
            before = testCase.fileList();
            state = rng;
            output = evalc('first = run_demo("quick", args{:});');
            second = run_demo("quick", args{:});
            testCase.verifyEqual(first.Prediction, second.Prediction);
            testCase.verifyEqual(first.Baseline.Summary, second.Baseline.Summary);
            testCase.verifyEqual(first.Nested.Summary, second.Nested.Summary);
            testCase.verifyEqual(first.Final.Summary, second.Final.Summary);
            testCase.verifyEqual(testCase.fileList(), before);
            testCase.verifyEqual(rng, state);
            for label = ["Synthetic fixture | baseline CV", "Synthetic fixture | nested CV", ...
                    "Synthetic fixture final models", "Training example | software demonstration", ...
                    "AccuracyPct", "AccuracySDPct", "AUCSD", "ReducedFeatures", ...
                    "Projection", "Normalization", "ClassifierFitMs", "PipelineFitMs", ...
                    "ClassifierBatchMs", "PipelineBatchMs", "BatchSize", "revision"]
                testCase.verifyTrue(contains(output, label), label);
            end
            testCase.verifyFalse(isfield(first, 'Independent'));
            testCase.verifyEqual(first.Final.OutputDirectory, testCase.Final);
            testCase.verifyEqual(first.Baseline.OutputDirectory, testCase.Baseline);
            summary = first.Prediction.Summary;
            testCase.verifyEqual(summary.Method.', ["pca-bayes","lda-bayes","pca-mlp","lda-mlp"]);
            testCase.verifyEqual(summary.Label, double(summary.Score > 0));
            testCase.verifyEqual(summary.ReducedFeatures.', [10 1 20 1]);
            testCase.verifyEqual(summary.OriginalFeatures, 4096*ones(4,1));
            testCase.verifyEqual(summary.ScoreType.', ["Bayes log-posterior odds", ...
                "Bayes log-posterior odds", "MLP logit", "MLP logit"]);
            pipelines = loadFinalModels(testCase.Final);
            for k = 1:numel(pipelines)
                [y, score] = predictPipeline(pipelines(k), {imread(testCase.Image)});
                testCase.verifyEqual(summary.Label(k), y);
                testCase.verifyEqual(summary.Score(k), score);
            end
        end

        function unavailableIsNonfatalAndMakesNoFigure(testCase)
            config = testCase.options();
            config.TestingPath = fullfile(testCase.Work, "absent");
            before = testCase.fileList();
            [output, result] = capturedDemo("independent-status", config);
            testCase.verifyEqual(result.Independent.Status, "unavailable");
            testCase.verifyEmpty(result.Independent.Records);
            testCase.verifyTrue(contains(output, "Synthetic independent testing dataset unavailable."));
            testCase.verifyTrue(contains(output, "Accuracy, ROC, AUC, and inference time remain pending."));
            testCase.verifyEqual(testCase.fileList(), before);
        end

        function savedRetrospectiveAttemptsShowTheirScopeForEveryStatus(testCase)
            invalid = fullfile(testCase.Work, "invalid-retrospective");
            mkdir(invalid);
            writelines("Unreadable PNG", fullfile(invalid, "man_1_1.png"));
            testingPaths = [testCase.Testing, fullfile(testCase.Work, "absent-retrospective"), ...
                testCase.Training, invalid];
            statuses = ["complete", "unavailable", "blocked", "incomplete"];
            headings = ["Loaded saved independent evaluation", statuses(2:end)];
            scope = "Retrospective held-out validation";
            config = testCase.options();
            config.ShowFigures = false;
            config.Verbosity = "summary";
            for k = 1:numel(statuses)
                attempt = run_independent_testing(testCase.Final, testingPaths(k), ...
                    EvaluationMode="retrospective", GeneratePlots=false, ...
                    OutputDirectory=fullfile(testCase.Work, "retrospective-status"));
                testCase.assertEqual(attempt.Status, statuses(k), attempt.Reason);
                config.IndependentAttempt = attempt.OutputDirectory;
                [output, demo] = capturedDemo("independent-status", config);
                testCase.verifyEqual(demo.Independent.Status, statuses(k));
                testCase.verifyEqual(demo.Independent.Context, scope);
                testCase.verifyTrue(contains(output, scope + " | " + headings(k)));
            end

            [output, menu] = scriptedMenu(config, ["11", "0"]);
            testCase.verifyEqual(menu.LastResult.Independent.Status, "incomplete");
            testCase.verifyEqual(menu.LastResult.Independent.Context, scope);
            testCase.verifyEmpty(menu.LastResult.Independent.Records);
            testCase.verifyTrue(contains(output, scope + " | incomplete"));
        end

        function evaluatesAndReloadsSyntheticAttemptUnderConfiguredOutput(testCase)
            config = testCase.options();
            config.OutputDirectory = fullfile(testCase.Output, "test-evaluation");
            args = namedargs2cell(config);
            ready = run_demo("independent-status", args{:}, TestingPath=testCase.Testing);
            testCase.verifyEqual(ready.Independent.Status, "ready");
            result = run_demo("independent", args{:}, TestingPath=testCase.Testing);
            testCase.assertEqual(result.Independent.Status, "complete");
            path = result.Independent.OutputDirectory;
            testCase.verifyTrue(startsWith(path, fullfile(config.OutputDirectory, "independent-test")));
            testCase.verifyEqual([result.Independent.Records.EvaluationStage], repmat("synthetic", 1, 4));
            testCase.verifyEqual([result.Independent.Records.NumEvaluationSamples], 6*ones(1,4));
            metadata = jsondecode(fileread(fullfile(path, "test-metadata.json")));
            testCase.verifyFalse(metadata.OfficialEvaluation);
            before = testCase.fileList();
            saved = run_demo("independent", args{:}, IndependentAttempt=path, TestingPath=missing);
            testCase.verifyEqual(saved.Independent.Summary, result.Independent.Summary);
            testCase.verifyEqual(testCase.fileList(), before);
            testCase.verifyError(@() run_demo("independent-status", FinalRun=testCase.Final, ...
                IndependentAttempt=path), 'genderRecognition:DemoDataScope');
            other = fullfile(testCase.Work, "different-run");
            copyfile(path, other);
            metadata.TrainingCompletedUTC = "Different final training timestamp";
            writelines(jsonencode(metadata), fullfile(other, "test-metadata.json"));
            testCase.verifyError(@() run_demo("independent-status", args{:}, IndependentAttempt=other), ...
                'genderRecognition:DemoIndependentMismatch');

            copy = fullfile(fileparts(path), "attempt-second");
            copyfile(path, copy);
            testCase.verifyError(@() run_demo("independent-status", args{:}, TestingPath=testCase.Testing), ...
                'genderRecognition:DemoAmbiguousRun');
        end

        function rejectsDifferentIndependentPathBeforeCreatingAttempt(testCase)
            config = testCase.options();
            config.OutputDirectory = fullfile(testCase.Output, "different-holdouts");
            config.TestingPath = testCase.Testing;
            args = namedargs2cell(config);
            a = run_demo("independent", args{:});
            testCase.assertEqual(a.Independent.Status, "complete");
            other = fullfile(testCase.Work, "second-holdout");
            copyfile(testCase.Testing, other);
            images = dir(fullfile(other, "*.png"));
            changePixel(fullfile(images(1).folder, images(1).name));
            config.TestingPath = other;
            args = namedargs2cell(config);
            before = testCase.fileList();
            models = loadFinalModels(testCase.Final);
            testCase.verifyError(@() run_demo("independent", args{:}), ...
                'genderRecognition:DemoTestingPathMismatch');
            testCase.verifyError(@() run_demo("independent-status", args{:}), ...
                'genderRecognition:DemoTestingPathMismatch');
            testCase.verifyEqual(testCase.fileList(), before);
            testCase.verifyEqual(loadFinalModels(testCase.Final), models);

            b = run_independent_testing(testCase.Final, other, GeneratePlots=false, ...
                OutputDirectory=fullfile(config.OutputDirectory, "independent-test"));
            testCase.assertEqual(b.Status, "complete");
            selected = run_demo("independent", args{:});
            testCase.verifyEqual(selected.Independent.OutputDirectory, b.OutputDirectory);
            testCase.verifyEqual(selected.Independent.Source, "saved");
        end

        function batchReuseChecksFingerprintBeforeAmbiguity(testCase)
            config = testCase.menuOptions("batch-fingerprints");
            config.FinalRun = testCase.Final;
            config.TestingPath = fullfile(testCase.Work, "batch-fingerprint-holdout");
            config.EvaluationMode = "general";
            copyRun(testCase.Testing, config.TestingPath);
            image = fullfile(config.TestingPath, "man_1_1.png");
            args = namedargs2cell(config);
            first = run_demo("independent", args{:});
            testCase.assertEqual(first.Independent.Source, "new");
            changePixel(image);
            second = run_demo("independent", args{:});
            testCase.assertEqual(second.Independent.Source, "new");
            testCase.verifyNotEqual(first.Independent.Metadata.DatasetSHA256, second.Independent.Metadata.DatasetSHA256);

            secondPath = second.Independent.OutputDirectory;
            corrupt = fullfile(fileparts(secondPath), "attempt-corrupt");
            copyRun(secondPath, corrupt);
            writelines("tampered", fullfile(corrupt, "predictions.mat"));
            before = testCase.fileList();
            saved = run_demo("independent", args{:});
            testCase.verifyEqual(saved.Independent.Source, "saved");
            testCase.verifyEqual(saved.Independent.OutputDirectory, secondPath);
            testCase.verifyEqual(testCase.fileList(), before);

            forced = run_demo("independent", args{:}, ForceEvaluation=true);
            testCase.verifyEqual(forced.Independent.Source, "new");
            testCase.verifyNotEqual(forced.Independent.OutputDirectory, secondPath);
            testCase.verifyEqual(forced.Independent.Metadata.DatasetSHA256, second.Independent.Metadata.DatasetSHA256);
            testCase.verifyError(@() run_demo("independent", args{:}), 'genderRecognition:DemoAmbiguousRun');

            changePixel(image);
            restored = run_demo("independent", args{:});
            testCase.verifyEqual(restored.Independent.OutputDirectory, first.Independent.OutputDirectory);
            movefile(config.TestingPath, config.TestingPath + "-offline");
            before = testCase.fileList();
            offline = run_demo("independent", args{:}, IndependentAttempt=secondPath);
            testCase.verifyEqual(offline.Independent.Dataset.Predictions, second.Independent.Dataset.Predictions);
            testCase.verifyEqual(offline.Independent.Source, "saved");
            testCase.verifyEqual(testCase.fileList(), before);
        end

        function reusesCanonicalPathsAndShowsActualOfflineProvenance(testCase)
            original = fullfile(testCase.Work, "offline-holdout");
            copyfile(testCase.Testing, original);
            config = testCase.options();
            config.OutputDirectory = fullfile(testCase.Output, "offline-evaluation");
            config.TestingPath = original;
            [output, first] = capturedDemo("independent", config);
            testCase.assertEqual(first.Independent.Status, "complete");
            testCase.verifyEqual(first.Independent.Source, "new");
            testCase.verifyTrue(contains(output, "Newly evaluated independent results"));
            [parent, name] = fileparts(original);
            if ispc
                name = upper(name);
            end
            config.TestingPath = fullfile(parent, name, "..", name);
            [output, saved] = capturedDemo("independent", config);
            testCase.verifyEqual(saved.Independent.Summary, first.Independent.Summary);
            testCase.verifyEqual(saved.Independent.Source, "saved");
            testCase.verifyTrue(contains(output, "Loaded saved independent evaluation"));
            testCase.verifyTrue(contains(output, "Evaluated testing directory: " + first.Independent.TestingPath));

            movefile(original, original + "-moved");
            testCase.assertFalse(isfolder(original));
            config.IndependentAttempt = first.Independent.OutputDirectory;
            config.TestingPath = missing;
            before = testCase.fileList();
            [output, saved] = capturedDemo("independent-status", config);
            testCase.verifyEqual(saved.Independent.Summary, first.Independent.Summary);
            testCase.verifyEqual(saved.Independent.Source, "saved");
            testCase.verifyEqual(saved.Independent.TestingPath, first.Independent.TestingPath);
            testCase.verifyEqual(saved.Independent.NumEvaluationSamples, 6);
            testCase.verifyFalse(saved.Independent.OfficialEvaluation);
            for item = ["Loaded saved independent evaluation", "Evaluated testing directory: " + ...
                    saved.Independent.TestingPath, saved.Independent.OutputDirectory, ...
                    saved.Independent.TrainingRevision, saved.Independent.CompletedUTC, "6 images", ...
                    "Synthetic independent testing"]
                testCase.verifyTrue(contains(output, item), item);
            end
            testCase.verifyEqual(testCase.fileList(), before);
        end

        function rejectsGenuinelyDifferentTrainingDataset(testCase)
            training = fullfile(testCase.Work, "other-training");
            mkdir(training);
            [~, ~, ~, settings] = cvFixture(training);
            images = dir(fullfile(training, "*.png"));
            changePixel(fullfile(images(1).folder, images(1).name));
            settings.OutputDirectory = fullfile(testCase.Work, "other-cv");
            settings.ExportResults = true;
            different = run_cross_validation(training, settings);
            config = testCase.options();
            config.BaselineRun = different.OutputDirectory;
            args = namedargs2cell(config);
            testCase.verifyError(@() run_demo("quick", args{:}), 'genderRecognition:DemoArtifactMismatch');
            testCase.verifyError(@() run_demo("quick", args{:}, CVMode="baseline"), ...
                'genderRecognition:DemoArtifactMismatch');
            single = run_demo("results", args{:}, CVMode="baseline");
            testCase.verifyEqual(single.Baseline.OutputDirectory, different.OutputDirectory);
            models = run_demo("models", args{:});
            testCase.verifyEqual(models.Final.OutputDirectory, testCase.Final);
        end

        function rejectsDifferentOuterFoldsBeforeComparison(testCase)
            [~, ~, ~, settings] = cvFixture();
            settings = nestedConfig(settings);
            settings.Partition.RandomSeed = 91;
            settings.OutputDirectory = fullfile(testCase.Work, "other-folds");
            settings.ExportResults = true;
            different = run_cross_validation(testCase.Training, settings);
            baseline = loadCrossValidationRun(testCase.Baseline);
            testCase.assertNotEqual(baseline.Partition.SampleToFold(:), different.Partition.SampleToFold(:));
            config = testCase.options();
            config.NestedRun = different.OutputDirectory;
            args = namedargs2cell(config);
            before = testCase.fileList();
            testCase.verifyError(@() run_demo("results", args{:}), 'genderRecognition:DemoArtifactMismatch');
            testCase.verifyError(@() run_demo("figures", args{:}), 'genderRecognition:DemoArtifactMismatch');
            testCase.verifyEqual(testCase.fileList(), before);
            single = run_demo("results", args{:}, CVMode="nested");
            testCase.verifyEqual(single.Nested.OutputDirectory, different.OutputDirectory);
        end

        function missingDatasetProvenanceAllowsStandaloneInspection(testCase)
            copy = fullfile(testCase.Work, "legacy-baseline");
            copyfile(testCase.Baseline, copy);
            path = fullfile(copy, "experiment-metadata.json");
            metadata = jsondecode(fileread(path));
            metadata.Dataset = rmfield(metadata.Dataset, 'DecodedSHA256');
            writelines(jsonencode(metadata), path);
            config = testCase.options();
            config.BaselineRun = copy;
            args = namedargs2cell(config);
            testCase.verifyError(@() run_demo("quick", args{:}), ...
                'genderRecognition:DemoProvenanceUnavailable');
            single = run_demo("results", args{:}, CVMode="baseline");
            testCase.verifyEqual(single.Baseline.OutputDirectory, copy);
        end

        function allowsDifferentRevisionsAndConfigurationsButRejectsMixedScopes(testCase)
            copy = fullfile(testCase.Work, "baseline-other-revision");
            copyfile(testCase.Baseline, copy);
            path = fullfile(copy, "experiment-metadata.json");
            metadata = jsondecode(fileread(path));
            metadata.RepositoryCommit = "synthetic-previous-revision";
            writelines(jsonencode(metadata), path);
            config = testCase.options();
            config.BaselineRun = copy;
            [output, quick] = capturedDemo("quick", config);
            testCase.verifyTrue(contains(output, "Training artifact compatibility verified"));
            testCase.verifyNotEqual(string(quick.Baseline.Metadata.RepositoryCommit), quick.Final.Revision);
            testCase.verifyNotEqual(string(quick.Baseline.Metadata.RepositoryCommit), ...
                string(quick.Nested.Metadata.RepositoryCommit));
            testCase.verifyEqual(quick.Baseline.Config.Pipeline.PCA.NumComponents, 2);
            testCase.verifyEqual(quick.Nested.Config.Pipeline.PCA.NumComponents, 3);
            testCase.verifyEqual(quick.Final.Summary.NumFeatures(1), 10);

            metadata.Dataset.MatchesExpectedProfile = true;
            writelines(jsonencode(metadata), path);
            args = namedargs2cell(config);
            testCase.verifyError(@() run_demo("quick", args{:}), 'genderRecognition:DemoDataScope');
            config.CVMode = "baseline";
            config.Synthetic = false;
            args = namedargs2cell(config);
            testCase.verifyError(@() run_demo("quick", args{:}), 'genderRecognition:DemoDataScope');
        end

        function ambiguousCVRequiresExplicitSelection(testCase)
            copy = fullfile(fileparts(testCase.Baseline), "run-second");
            copyfile(testCase.Baseline, copy);
            testCase.addTeardown(@() rmdir(copy, 's'));
            config = testCase.options();
            config.BaselineRun = "";
            args = namedargs2cell(config);
            testCase.verifyError(@() run_demo("results", args{:}), 'genderRecognition:DemoAmbiguousRun');
            selected = run_demo("results", BaselineRun=copy, NestedRun=testCase.Nested, Synthetic=true);
            testCase.verifyEqual(selected.Baseline.OutputDirectory, copy);
        end

        function missingAndCorruptModelBundleAreExplicit(testCase)
            testCase.verifyError(@() run_demo("models", FinalRun=fullfile(testCase.Work, "missing"), ...
                Synthetic=true), 'genderRecognition:DemoMissingArtifact');
            corrupt = fullfile(testCase.Work, "bad-bundle");
            copyfile(testCase.Final, corrupt);
            writelines("tampered", fullfile(corrupt, "models", "lda-mlp.mat"));
            testCase.verifyError(@() run_demo("independent-status", FinalRun=corrupt, ...
                Synthetic=true, TestingPath=missing), 'genderRecognition:FinalArtifactInvalid');
        end

        function regeneratesLabeledMeanAndFoldFigures(testCase)
            args = namedargs2cell(testCase.options());
            figures = run_demo("figures", args{:}, FoldROC=true);
            folder = figures.FigureDirectory;
            testCase.verifyTrue(startsWith(folder, testCase.Output));
            testCase.verifyTrue(isfile(fullfile(folder, "baseline", "mean-roc.png")));
            testCase.verifyTrue(isfile(fullfile(folder, "nested", "fold-roc.pdf")));
            testCase.verifyTrue(isfile(fullfile(folder, "baseline-vs-nested.pdf")));
            for stage = ["baseline", "nested"]
                png = imread(fullfile(folder, stage, "model-complexity.png"));
                testCase.verifyGreaterThan(nnz(png < 128), 0);
                testCase.verifyTrue(isfile(fullfile(folder, stage, "model-complexity.pdf")));
            end
            testCase.verifyFalse(isfolder(fullfile(folder, "independent")));
        end

        function numberedMenuRunsFreshWorkflowAndReusesItsSelections(testCase)
            config = testCase.menuOptions("fresh-menu");
            config.TestingPath = fullfile(testCase.Work, "no-official-test");
            [~, ~, ~, overrides] = cvFixture();
            overrides = nestedConfig(overrides);
            config.SyntheticCVOverrides = overrides;
            [log, menu] = scriptedMenu(config, ["wrong", "18", "5", "0", "14", ...
                "1", "2", "3", "4", "5", "1", "6", "1", "8", "1", "14", "0", "0"]);
            for expected = ["Enter a number from 0 to 16", "Cancelled", "Returning to the main menu", ...
                    "No compatible saved", "Part A", "Part D", "dataset unavailable", ...
                    "1. Analyze training dataset", "2. Analyze five-fold partitioning", ...
                    "3. Analyze PCA features", "4. Analyze Fisher LDA features", ...
                    "5. Run baseline five-fold cross-validation", "6. Run nested CV and hyperparameter search", ...
                    "7. Inspect cross-validation results", "8. Train final models", ...
                    "9. Verify and inspect saved models", "10. Classify one local image", ...
                    "11. Check independent testing status", "12. Run independent testing", ...
                    "13. Display and export experimental figures", "14. Run complete demonstration", ...
                    "15. Manage and reset experiment results", "16. Run full experiment pipeline", "0. Exit"]
                testCase.verifyTrue(contains(log, expected), expected);
            end
            testCase.verifyFalse(contains(log, "InvalidFoldNumber"));
            testCase.assertTrue(isfield(menu.LastResult, 'Independent'), log);
            testCase.verifyEqual(menu.LastResult.Independent.Status, "unavailable");
            testCase.verifyEmpty(menu.LastResult.Independent.Records);
            for mode = ["Baseline", "Nested"]
                selected = menu.(mode + "Run");
                testCase.verifyTrue(startsWith(selected, fullfile(config.OutputDirectory, ...
                    "cross-validation", lower(mode))));
                run = loadCrossValidationRun(selected);
                testCase.verifyEqual(string(run.Config.TrainingPath), testCase.Training);
                testCase.verifyEqual(string(run.Config.Mode), lower(mode));
            end
            testCase.verifyTrue(startsWith(menu.FinalRun, fullfile(config.OutputDirectory, "final-evaluation")));
            testCase.verifyEqual(menu.LastResult.Final.Comparison.OuterAssignment, ...
                loadCrossValidationRun(menu.BaselineRun).Partition.SampleToFold);
            before = testCase.fileList();
            [log, reopened] = scriptedMenu(config, ["5", "1", "6", "1", "8", "1", "14", "0", "0"]);
            testCase.verifyEqual(reopened.FinalRun, menu.FinalRun);
            testCase.verifyEqual(reopened.BaselineRun, menu.BaselineRun);
            testCase.verifyEqual(reopened.NestedRun, menu.NestedRun);
            testCase.verifyEqual(count(log, "A compatible saved result is available"), 3);
            testCase.verifyEqual(testCase.fileList(), before);
        end

        function menuDiagnosticsAndSingleImageReturnUsefulResults(testCase)
            config = testCase.menuOptions("diagnostics");
            config.FinalRun = testCase.Final;
            config.ImagePicker = @(~, ~) testCase.Image;
            for choice = 1:4
                [log, result] = scriptedMenu(config, [string(choice), "0"]);
                fields = ["Dataset", "Partition", "PCA", "LDA"];
                testCase.verifyTrue(isfield(result.LastResult, fields(choice)), log);
            end
            [log, result] = scriptedMenu(config, ["9", "10", "11", "0"]);
            testCase.verifyTrue(contains(log, "verified"));
            testCase.verifyTrue(contains(log, "Bayes log-posterior odds"));
            testCase.verifyTrue(contains(log, "MLP logit"));
            testCase.verifyTrue(contains(log, "Training example"));
            testCase.verifyEqual(result.LastResult.Independent.Status, "ready");
            config.ImagePicker = @(~, ~) "";
            [log, result] = scriptedMenu(config, ["10", "0"]);
            testCase.verifyTrue(contains(log, "Cancelled"));
            testCase.verifyEmpty(fieldnames(result.LastResult));
            config.TrainingPath = fullfile(testCase.Work, "missing-training");
            [log, result] = scriptedMenu(config, ["1", "9", "0"]);
            testCase.verifyTrue(contains(log, "Check TrainingPath"));
            testCase.verifyEqual(result.LastResult.Final.OutputDirectory, testCase.Final);
        end

        function selectsNumberedCandidateAndIgnoresBadArtifacts(testCase)
            config = testCase.menuOptions("multiple-runs");
            parent = fullfile(config.OutputDirectory, "cross-validation", "baseline");
            copyRun(testCase.Baseline, fullfile(parent, "run-a"));
            copyRun(testCase.Baseline, fullfile(parent, "run-b"));
            mkdir(fullfile(parent, "run-c.incomplete"));
            corrupt = fullfile(parent, "run-d");
            copyRun(testCase.Baseline, corrupt);
            writelines("invalid", fullfile(corrupt, "evaluation-results.json"));
            other = fullfile(parent, "run-e");
            copyRun(testCase.Baseline, other);
            path = fullfile(other, "experiment-metadata.json");
            metadata = jsondecode(fileread(path));
            metadata.Dataset.DecodedSHA256 = repmat('b', 1, 64);
            writelines(jsonencode(metadata), path);
            [log, result] = scriptedMenu(config, ["7", "1", "0", "7", "1", "3", "2", "0"]);
            testCase.verifyTrue(contains(log, "Selection Required"));
            testCase.verifyTrue(contains(log, "source commit"));
            testCase.verifyTrue(contains(log, "Enter a number from 0 to 2"));
            testCase.verifyEqual(result.BaselineRun, fullfile(parent, "run-b"));
            config.BaselineRun = corrupt;
            [log, result] = scriptedMenu(config, ["7", "1", "0"]);
            testCase.verifyTrue(contains(log, "Invalid"));
            testCase.verifyEqual(result.BaselineRun, corrupt);
            config.BaselineRun = other;
            [log, ~] = scriptedMenu(config, ["7", "1", "0"]);
            testCase.verifyTrue(contains(log, "Incompatible"));
            config.BaselineRun = fullfile(parent, "run-c.incomplete");
            [log, ~] = scriptedMenu(config, ["7", "1", "0"]);
            testCase.verifyTrue(contains(log, "Incomplete"));
        end

        function changingFoldsInvalidatesDownstreamSelections(testCase)
            config = testCase.menuOptions("invalidation");
            config.BaselineRun = testCase.Baseline;
            original = fullfile(config.OutputDirectory, "cross-validation", "nested", "run-a");
            copyRun(testCase.Nested, original);
            bundle = run_final_training(testCase.Training, Synthetic=true, ...
                BaselineRun=testCase.Baseline, NestedRun=original, ...
                OutputDirectory=fullfile(config.OutputDirectory, "final-evaluation"), ...
                Benchmark=struct('WarmupRuns', 0, 'NumRepeats', 1));
            [~, ~, ~, cv] = cvFixture();
            cv = nestedConfig(cv);
            cv.Partition.RandomSeed = 91;
            cv.ExportResults = true;
            cv.OutputDirectory = fullfile(testCase.Work, "temp-folds");
            different = run_cross_validation(testCase.Training, cv);
            changed = fullfile(fileparts(original), "run-b");
            copyRun(different.OutputDirectory, changed);
            config.TestingPath = fullfile(testCase.Work, "absent");
            [log, ready] = scriptedMenu(config, ["14", "0", "0"]);
            testCase.verifyFalse(contains(log, "Select an artifact"));
            testCase.verifyEqual(ready.NestedRun, original);
            testCase.verifyEqual(ready.FinalRun, bundle.OutputDirectory);
            [log, result] = scriptedMenu(config, ["9", "7", "2", "2", "14", "0"]);
            testCase.verifyTrue(contains(log, "Cleared incompatible final models"));
            testCase.verifyTrue(contains(log, "No compatible saved"));
            testCase.verifyEqual(result.NestedRun, changed);
            testCase.verifyEqual(result.FinalRun, "");
            testCase.verifyEqual(result.BaselineRun, testCase.Baseline);
            testCase.verifyTrue(isfolder(bundle.OutputDirectory));
        end

        function completesWithSavedIndependentResultsAndNeverFits(testCase)
            config = testCase.menuOptions("saved-presentation");
            config.BaselineRun = testCase.Baseline;
            config.NestedRun = testCase.Nested;
            config.FinalRun = testCase.Final;
            config.ImagePicker = @(~, ~) "";
            [log, tested] = scriptedMenu(config, ["12", "1", "1", "11", "0"]);
            testCase.assertTrue(isfield(tested.LastResult, 'Independent'), log);
            testCase.verifyEqual(tested.LastResult.Independent.Status, "complete");
            testCase.verifyEqual(tested.LastResult.Independent.Source, "saved");
            testCase.verifyTrue(startsWith(tested.IndependentAttempt, fullfile(config.OutputDirectory, "independent-test")));
            before = testCase.fileList();
            profile clear
            profile on
            stopProfiler = onCleanup(@() profile('off'));
            [log, demo] = scriptedMenu(config, ["14", "1", "0"]);
            info = profile('info');
            clear stopProfiler
            result = demo.LastResult;
            testCase.verifyTrue(contains(log, "Image selection cancelled"));
            testCase.verifyFalse(isfield(result, 'Prediction'));
            testCase.verifyTrue(contains(log, "training-side cross-validation"));
            testCase.verifyTrue(contains(log, "Synthetic independent testing"));
            testCase.verifyEqual([result.Baseline.Records.EvaluationStage], repmat("cross-validation", 1, 20));
            testCase.verifyEqual([result.Independent.Records.EvaluationStage], repmat("synthetic", 1, 4));
            testCase.verifyEqual(result.Independent.OutputDirectory, tested.IndependentAttempt);
            for entry = ["run_cross_validation", "run_final_training", "run_independent_testing", ...
                    "crossValidatePipelines", "selectPipelineConfig", "fitPipeline", "benchmarkPipelineFit"]
                testCase.verifyFalse(any(contains(string({info.FunctionTable.FunctionName}), entry)), entry);
            end
            testCase.verifyEqual(testCase.fileList(), before);
            args = namedargs2cell(config);
            completed = run_demo("complete", args{:}, ImagePath=testCase.Image);
            testCase.verifySize(completed.Prediction.Summary, [4 8]);
            [log, figures] = scriptedMenu(config, ["13", "1", "0"]);
            testCase.assertTrue(isfield(figures.LastResult, 'FigureDirectory'), log);
            testCase.verifyTrue(isfile(fullfile(figures.LastResult.FigureDirectory, "baseline", "mean-roc.png")));
            testCase.verifyTrue(isfile(fullfile(figures.LastResult.FigureDirectory, "baseline", "model-complexity.pdf")));
        end

        function opensTestingDashboardAndReloadsTheSameGeneralScope(testCase)
            config = testCase.menuOptions("general-testing-dashboard");
            config.TrainingPath = testCase.Training;
            config.TestingPath = fullfile(testCase.Work, "dashboard-holdout");
            copyRun(testCase.Testing, config.TestingPath);
            config.BaselineRun = testCase.Baseline;
            config.NestedRun = testCase.Nested;
            config.FinalRun = testCase.Final;
            config.ShowFigures = usejava('awt');
            config.ImagePicker = @(~, ~) "";
            [log, tested] = scriptedMenu(config, ["12", "2", "1", "0"]);
            testCase.assertTrue(isfield(tested.LastResult, 'Independent'), log);
            attempt = tested.LastResult.Independent;
            testCase.assertEqual(attempt.Status, "complete");
            testCase.verifyEqual(attempt.Context, "General evaluation");
            testCase.verifyEqual(attempt.Source, "new");
            if config.ShowFigures
                testCase.addTeardown(@() delete(findall(groot, 'Tag', 'gender-recognition-testing-dashboard')));
                fig = findall(groot, 'Tag', 'gender-recognition-testing-dashboard');
                testCase.assertNumElements(fig, 1);
                tabs = findall(fig, 'Tag', 'testing-dashboard-tabs');
                testCase.verifyEqual(string({tabs.Children.Title}), ...
                    ["Overview", "Accuracy and AUC", "ROC Curves", "Confusion Matrices", ...
                    "Inference Time", "Dataset Analysis", "Individual Predictions"]);
                for tab = tabs.Children.'
                    tabs.SelectedTab = tab;
                    drawnow;
                    testCase.verifyNotEmpty(tab.Children);
                end
                tableHandle = findall(fig, 'Tag', 'testing-prediction-table');
                selector = findall(fig, 'Tag', 'testing-method-filter');
                filter = findall(fig, 'Tag', 'testing-result-filter');
                testCase.verifyEqual(height(tableHandle.Data), attempt.NumEvaluationSamples);
                labels = ["Male"; "Female"];
                testCase.verifyEqual(tableHandle.Data.("Ground truth"), labels(1 + attempt.Dataset.Predictions(1).Labels));
                for item = reshape(attempt.Dataset.Predictions, 1, [])
                    testCase.verifyEqual(tableHandle.Data.(item.Method + " prediction"), labels(1 + item.Predictions));
                    testCase.verifyEqual(tableHandle.Data.(item.Method + " score"), item.Scores);
                end
                allRows = tableHandle.Data;
                tableHandle.CellSelectionCallback(tableHandle, struct('Indices', [1 1]));
                preview = findall(fig, 'Tag', 'testing-image-preview');
                testCase.verifyNotEmpty(findall(preview, 'Type', 'image'));
                selector.Value = char(attempt.Records(1).Method);
                selector.ValueChangedFcn(selector, []);
                prediction = attempt.Dataset.Predictions(1);
                testCase.verifyEqual(tableHandle.Data.(prediction.Method + " prediction"),labels(1 + prediction.Predictions));
                filter.Value = 'incorrect';
                filter.ValueChangedFcn(filter, []);
                testCase.verifyEqual(tableHandle.Data.Sample, find(prediction.Labels ~= prediction.Predictions));
                filter.Value = 'correct';
                filter.ValueChangedFcn(filter, []);
                testCase.verifyEqual(tableHandle.Data.Sample, find(prediction.Labels == prediction.Predictions));
                filter.Value = 'disagree';
                filter.ValueChangedFcn(filter, []);
                values = [attempt.Dataset.Predictions.Predictions];
                testCase.verifyEqual(tableHandle.Data.Sample, find(any(values ~= values(:, 1), 2)));
                movefile(config.TestingPath, config.TestingPath + "-offline");
                offline = demoPresentation.showTestingDashboard(attempt.OutputDirectory, config.OutputDirectory);
                rows = findall(offline, 'Tag', 'testing-prediction-table');
                testCase.verifyEqual(rows.Data, allRows);
                movefile(config.TestingPath + "-offline", config.TestingPath);
            end
            config.ShowFigures = false;
            [~, loaded] = scriptedMenu(config, ["12", "2", "1", "14", "1", "0"]);
            testCase.verifyEqual(loaded.LastResult.Independent.OutputDirectory, attempt.OutputDirectory);
            testCase.verifyEqual(loaded.LastResult.Independent.Context, "General evaluation");
            testCase.verifyEqual(loaded.LastResult.Independent.Source, "saved");
            [log, exported] = scriptedMenu(config, ["13", "4", "0"]);
            testCase.assertTrue(isfield(exported.LastResult, 'FigureDirectory'), log);
            testCase.verifyTrue(isfile(fullfile(exported.LastResult.FigureDirectory, "independent", ...
                "individual-predictions.csv")));
            inputs = dir(fullfile(config.TestingPath, "*.png"));
            changePixel(fullfile(inputs(1).folder, inputs(1).name));
            [log, changed] = scriptedMenu(config, ["12", "2", "1", "0"]);
            testCase.assertTrue(isfield(changed.LastResult, 'Independent'), log);
            testCase.verifyEqual(changed.LastResult.Independent.Source, "new");
            testCase.verifyNotEqual(changed.IndependentAttempt, attempt.OutputDirectory);
        end

        function completeDemoChecksFingerprintBeforePreferringSelection(testCase)
            config = testCase.menuOptions("stale-testing-selection");
            config.BaselineRun = testCase.Baseline;
            config.NestedRun = testCase.Nested;
            config.FinalRun = testCase.Final;
            config.TestingPath = fullfile(testCase.Work, "stale-selection-holdout");
            config.EvaluationMode = "general";
            copyRun(testCase.Testing, config.TestingPath);
            image = fullfile(config.TestingPath, "man_1_1.png");
            args = namedargs2cell(config);
            original = run_demo("independent", args{:});
            originalPath = original.Independent.OutputDirectory;
            changePixel(image);

            choices = ["12", "2", "1", "14", "0", "14", "0", "0"];
            index = 0;
            before = strings(0, 1);
            stale = "";
            stopProfiler = onCleanup(@() profile('off'));
            result = run_demo("menu", args{:}, MenuInput=@nextChoice);
            info = profile('info');
            clear stopProfiler
            testCase.assertNumElements(stale, 1);
            testCase.verifyEqual(result.LastResult.Independent.OutputDirectory, originalPath);
            testCase.verifyEqual(result.IndependentAttempt, originalPath);
            testCase.verifyEqual(result.LastResult.Independent.Context, "General evaluation");
            testCase.verifyEqual(testCase.fileList(), before);
            forbidden = ["run_cross_validation", "run_final_training", "run_independent_testing", ...
                "fitPCA", "fitLDA", "fitPipeline", "selectPipelineConfig", "benchmarkPipelineInference"];
            testCase.verifyFalse(any(contains(string({info.FunctionTable.FunctionName}), forbidden)));

            explicit = run_demo("complete", args{:}, IndependentAttempt=stale);
            testCase.verifyEqual(explicit.Independent.OutputDirectory, stale);
            movefile(config.TestingPath, config.TestingPath + "-offline");
            offline = run_demo("complete", args{:}, IndependentAttempt=stale);
            testCase.verifyEqual(offline.Independent.OutputDirectory, stale);
            testCase.verifyEqual(offline.Independent.Dataset.Predictions, explicit.Independent.Dataset.Predictions);
            movefile(config.TestingPath + "-offline", config.TestingPath);
            writelines("tampered", fullfile(stale, "predictions.mat"));
            invalid = run_demo("complete", args{:}, IndependentAttempt=stale);
            testCase.verifyEqual(invalid.Independent.Status, "incompatible or invalid saved attempt");
            testCase.verifyEqual(invalid.Independent.OutputDirectory, "");

            function choice = nextChoice(~)
                index = index + 1;
                choice = choices(index);
                if index == 4
                    entries = dir(fullfile(fileparts(originalPath), 'attempt-*', 'test-metadata.json'));
                    stale = setdiff(string({entries.folder}), originalPath);
                    changePixel(image);
                    before = testCase.fileList();
                    profile clear
                    profile on
                elseif index == 6
                    testCase.verifyEqual(testCase.fileList(), before);
                    copyRun(originalPath, fullfile(fileparts(originalPath), "attempt-same-fingerprint"));
                    before = testCase.fileList();
                end
            end
        end

        function frozenRecommendationMustMatchTheModelConfigurations(testCase)
            config = testCase.options();
            config.NestedRun = fullfile(testCase.Work, "recommendation-nested");
            config.FinalRun = fullfile(testCase.Work, "recommendation-models");
            copyRun(testCase.Nested, config.NestedRun);
            copyRun(testCase.Final, config.FinalRun);
            cvPath = fullfile(config.NestedRun, "experiment-config.json");
            cv = jsondecode(fileread(cvPath));
            cv.Search.RecommendFinal = true;
            cv.Search.NumFolds = 4;
            writelines(jsonencode(cv), cvPath);
            metadataPath = fullfile(config.NestedRun, "experiment-metadata.json");
            metadata = jsondecode(fileread(metadataPath));
            metadata.FinalSelectionStatus = "complete";
            writelines(jsonencode(metadata), metadataPath);
            frozenPath = fullfile(config.FinalRun, "frozen-configurations.json");
            frozen = jsondecode(fileread(frozenPath));
            recommendation = fullfile(config.NestedRun, "configuration-recommendations.json");
            writelines(jsonencode(frozen.Configurations), recommendation);
            frozen.SelectionProvenance.Source = "verified-issue-11-full-training-selection";
            linkRecommendation(config.FinalRun, frozen, recommendation);
            args = namedargs2cell(config);
            good = run_demo("quick", args{:});
            testCase.verifyEqual(good.Final.OutputDirectory, config.FinalRun);

            different = frozen.Configurations;
            different(1).Configuration.PCA.NumComponents = 11;
            writelines(jsonencode(different), recommendation);
            testCase.verifyError(@() run_demo("quick", args{:}), 'genderRecognition:DemoArtifactMismatch');
            linkRecommendation(config.FinalRun, frozen, recommendation);
            testCase.verifyError(@() run_demo("quick", args{:}), 'genderRecognition:DemoArtifactMismatch');
        end

        function availabilityAvoidsTestDecodingAndFailurePreservesSavedAttempt(testCase)
            config = testCase.menuOptions("protect-attempt");
            config.FinalRun = testCase.Final;
            config.TestingPath = fullfile(testCase.Work, "replace-test-contents");
            copyRun(testCase.Testing, config.TestingPath);
            args = namedargs2cell(config);
            original = run_demo("independent", args{:});
            testCase.assertEqual(original.Independent.Status, "complete");
            path = original.Independent.OutputDirectory;
            images = dir(fullfile(config.TestingPath, "*.png"));
            writelines("Unreadable test PNG", fullfile(images(1).folder, images(1).name));
            [log, result] = scriptedMenu(config, ["11", "12", "2", "0"]);
            testCase.verifyTrue(contains(log, "files, not verified"));
            testCase.verifyTrue(contains(log, "Loaded saved independent evaluation"));
            testCase.verifyTrue(contains(log, "General evaluation incomplete"));
            testCase.verifyTrue(contains(log, "Returning to the main menu"));
            testCase.verifyEqual(result.IndependentAttempt, path);
            testCase.verifyEqual(result.LastResult.Independent.Status, "complete");
        end

        function nonInteractiveCVActionsAcceptTrainingPathAndOutputDirectory(testCase)
            config = testCase.menuOptions("batch-cv");
            [~, ~, ~, cv] = cvFixture();
            args = namedargs2cell(config);
            for mode = ["Baseline", "Nested"]
                result = run_demo(lower(mode), args{:}, SyntheticCVOverrides=nestedConfig(cv));
                run = result.(mode);
                testCase.verifyEqual(run.Config.Mode, lower(mode));
                testCase.verifyEqual(run.Config.TrainingPath, testCase.Training);
                testCase.verifyTrue(startsWith(run.OutputDirectory, config.OutputDirectory));
            end
        end

        function rejectsSharedDatasetBeforeAnyMenuOrBatchDecode(testCase)
            config = testCase.menuOptions("invalid-shared-dataset");
            shared = fullfile(testCase.Work, "corrupt-holdout");
            mkdir(shared);
            writelines("Invalid PNG", fullfile(shared, "man_1_1.png"));
            writelines("Invalid PNG", fullfile(shared, "woman_1_1.png"));
            testCase.assertError(@() loadDataset(shared), 'genderRecognition:UnreadableImage');
            config.TrainingPath = shared;
            config.TestingPath = shared;
            config.ImagePath = fullfile(shared, "man_1_1.png");
            args = namedargs2cell(config);

            profile clear
            profile on
            stopProfiler = onCleanup(@() profile('off'));
            [log, menu] = scriptedMenu(config, string([1:14, 0]));
            for action = ["quick", "results", "baseline", "nested", "train", "models", ...
                    "image", "independent-status", "independent", "figures", "complete"]
                testCase.verifyError(@() run_demo(action, args{:}), 'genderRecognition:DemoDatasetOverlap', action);
            end
            info = profile('info');
            clear stopProfiler

            testCase.verifyTrue(contains(log, "Dataset configuration      : Invalid"));
            testCase.verifyTrue(contains(log, "Set TrainingPath and TestingPath to separate directories."));
            testCase.verifyEqual(count(log, "Returning to the main menu."), 14);
            testCase.verifyEmpty(fieldnames(menu.LastResult));
            testCase.verifyFalse(isfolder(config.OutputDirectory));
            testCase.verifyFalse(any(contains(string({info.FunctionTable.FunctionName}), ["loadDataset", "imread"])));
        end

        function rejectsRelativeAndAbsolutePathsToSameDirectory(testCase)
            root = java.io.File(finalInternal.root()).toPath();
            target = java.io.File(char(testCase.Testing)).toPath();
            testCase.assumeTrue(root.getRoot().equals(target.getRoot()), ...
                'Relative paths require the repository and fixture to be on the same volume.');
            relative = string(root.relativize(target).toString());
            testCase.verifyError(@() run_demo("complete", TrainingPath=relative, ...
                TestingPath=testCase.Testing, Synthetic=true), 'genderRecognition:DemoDatasetOverlap');
        end

        function rejectsRedundantPathsToSameDirectory(testCase)
            withSuffix = fullfile(testCase.Testing, "..", ".", "holdout") + filesep + filesep;
            training = testCase.Testing;
            if ispc
                training = upper(training);
            end
            testCase.verifyError(@() run_demo("baseline", TrainingPath=training, ...
                TestingPath=withSuffix, Synthetic=true), 'genderRecognition:DemoDatasetOverlap');
        end

        function rejectsLexicalTestComponentBeforeNormalizing(testCase)
            reserved = fullfile(testCase.Work, "TeSt");
            mkdir(reserved);
            training = fullfile(reserved, "..", "training");
            testCase.verifyError(@() run_demo("baseline", TrainingPath=training, ...
                TestingPath=testCase.Testing, Synthetic=true), 'genderRecognition:IndependentTestPath');
        end

        function checksLinkedDirectoryIdentityAndBothReservedNames(testCase)
            alias = fullfile(testCase.Work, "training-alias");
            makeDirectoryLink(testCase, alias, testCase.Training);
            testCase.verifyError(@() run_demo("train", TrainingPath=testCase.Training, ...
                TestingPath=alias, Synthetic=true), 'genderRecognition:DemoDatasetOverlap');

            % A reserved link can point at a non-reserved directory, and vice versa.
            parent = fullfile(testCase.Work, "reserved-link");
            mkdir(parent);
            lexicalTest = fullfile(parent, "test");
            makeDirectoryLink(testCase, lexicalTest, testCase.Training);
            parent = fullfile(testCase.Work, "reserved-target");
            canonicalTest = fullfile(parent, "test");
            mkdir(canonicalTest);
            canonicalAlias = fullfile(testCase.Work, "custom-dataset-alias");
            makeDirectoryLink(testCase, canonicalAlias, canonicalTest);

            config = testCase.menuOptions("reserved-linked-paths");
            for training = [lexicalTest, canonicalAlias]
                config.TrainingPath = training;
                [log, menu] = scriptedMenu(config, ["1", "0"]);
                testCase.verifyTrue(contains(log, "genderRecognition:IndependentTestPath"));
                testCase.verifyEmpty(fieldnames(menu.LastResult));
                testCase.verifyError(@() run_cross_validation(training), 'genderRecognition:IndependentTestPath');
                testCase.verifyError(@() run_final_training(training, Synthetic=true), ...
                    'genderRecognition:IndependentTestPath');
            end
            testCase.verifyEqual(finalInternal.resolvePath(lexicalTest), finalInternal.resolvePath(testCase.Training));
            testCase.verifyEqual(finalInternal.resolvePath(canonicalAlias), finalInternal.resolvePath(canonicalTest));
        end

        function rechecksDatasetPathsAfterWaitingForMenuChoice(testCase)
            config = testCase.menuOptions("changing-dataset-link");
            config.TestingPath = fullfile(testCase.Work, "late-holdout-link");
            args = namedargs2cell(config);
            nextChoice = "1";
            operation = @() run_demo("menu", args{:}, MenuInput=@readChoice); %#ok<NASGU> Used by evalc.
            [log, menu] = evalc('operation()');
            testCase.verifyTrue(contains(log, "Independent Test Dataset   : Unavailable"));
            testCase.verifyTrue(contains(log, "genderRecognition:DemoDatasetOverlap"));
            testCase.verifyEmpty(fieldnames(menu.LastResult));

            function value = readChoice(~)
                value = nextChoice;
                if value == "1"
                    makeDirectoryLink(testCase, config.TestingPath, config.TrainingPath);
                    nextChoice = "0";
                end
            end
        end

        function distinctAndMissingHoldoutsAllowTrainingAnalysis(testCase)
            config = testCase.menuOptions("distinct-datasets");
            for testing = [testCase.Testing, fullfile(testCase.Work, "missing-holdout")]
                config.TestingPath = testing;
                [log, menu] = scriptedMenu(config, ["1", "0"]);
                testCase.assertTrue(isfield(menu.LastResult, 'Dataset'), log);
                testCase.verifyGreaterThan(menu.LastResult.Dataset.NumImages, 0);
                status = "Unavailable";
                if isfolder(testing)
                    status = "Available (6 files, not verified)";
                end
                testCase.verifyTrue(contains(log, "Independent Test Dataset   : " + status));
            end
        end

        function completesFromSavedArtifactsWithBothDatasetDirectoriesMissing(testCase)
            config = testCase.options();
            config.TrainingPath = fullfile(testCase.Work, "offline-training");
            config.TestingPath = fullfile(testCase.Work, "offline-testing");
            config.OutputDirectory = fullfile(testCase.Work, "offline-demo");
            config.DiscoverDefaultRuns = false;
            config.ShowFigures = false;
            before = testCase.fileList();
            profile clear
            profile on
            stopProfiler = onCleanup(@() profile('off'));
            [log, menu] = scriptedMenu(config, ["14", "0", "0"]);
            info = profile('info');
            clear stopProfiler

            testCase.verifyTrue(contains(log, "Training Dataset           : Missing"));
            testCase.verifyTrue(contains(log, "Independent Test Dataset   : Unavailable"));
            testCase.verifyTrue(contains(log, "Complete Demonstration     : Ready"));
            testCase.verifyEqual(menu.LastResult.Baseline.OutputDirectory, testCase.Baseline);
            testCase.verifyEqual(menu.LastResult.Nested.OutputDirectory, testCase.Nested);
            testCase.verifyEqual(menu.LastResult.Final.OutputDirectory, testCase.Final);
            testCase.verifyEqual(menu.LastResult.Independent.Status, "unavailable");
            names = string({info.FunctionTable.FunctionName});
            testCase.verifyFalse(any(contains(names, ["imread", "fitPipeline", ...
                "run_cross_validation", "run_final_training", "run_independent_testing"])));
            testCase.verifyEqual(testCase.fileList(), before);
        end
    end

    methods (Test)
        function chartProvenanceSeparatesStageAndDataScope(testCase)
            config = testCase.options();
            [~, result] = capturedDemo("quick", config);
            for pair = {"Baseline", "Baseline CV"; "Nested", "Nested outer CV"}.'
                run = result.(pair{1});
                pages = demoPresentation.evaluationPages(run, pair{1});
                for page = pages
                    testCase.verifyTrue(startsWith(page.ExportTitle, pair{2} + " - "));
                    testCase.verifyTrue(contains(page.Note(1), "Synthetic fixture training dataset"));
                    testCase.verifyTrue(contains(page.Note(1), run.Metadata.Dataset.NumImages + " images"));
                    testCase.verifyTrue(contains(page.Note(1), numel(run.Folds) + " outer validation folds"));
                end
            end
            % Course-profile and official metadata fixtures exercise labels only.
            course = result.Baseline;
            course.Metadata.Dataset.MatchesExpectedProfile = true;
            course.Metadata.Dataset.TrainingProfile = "official";
            course.Metadata.Dataset.Synthetic = false;
            [stage, scope] = demoPresentation.cvProvenance(course);
            testCase.verifyEqual(stage, "Baseline CV");
            testCase.verifyTrue(startsWith(scope, "Course-profile training dataset"));
            official = struct('OfficialEvaluation', true, 'BatchSize', 100);
            [stage, source] = demoPresentation.independentProvenance(official.OfficialEvaluation, official.BatchSize);
            testCase.verifyEqual(stage, "Official independent testing");
            testCase.verifyEqual(source, "100 evaluated images | frozen final models");

            models = demoPresentation.modelPages(result.Final, loadFinalModels(testCase.Final));
            testCase.verifyEqual(models(2).ExportTitle, "Final full-training models - Training time");
            testCase.verifyTrue(contains(models(2).Note(1), "Synthetic fixture training dataset"));
            testCase.verifyTrue(contains(models(2).Note(1), result.Final.NumTrainingSamples + " images"));
        end

        function standaloneExportsRetainScalarAndMultilineHeadings(testCase)
            folder = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            previous = get(groot, 'DefaultFigureDeleteFcn');
            testCase.addTeardown(@() set(groot, 'DefaultFigureDeleteFcn', previous));
            caption = strings(0,1);
            heading = "";
            set(groot, 'DefaultFigureDeleteFcn', @inspect);
            page = demoPresentation.page("Export probe", [1 1], @(ax) plot(ax, 1:3), "Scalar provenance");
            demoPresentation.exportPage(page, folder.Folder, "scalar");
            testCase.verifyEqual(heading, "Export probe");
            testCase.verifyEqual(caption, "Scalar provenance");
            page = demoPresentation.withProvenance(page, "Synthetic fixture", ...
                ["First provenance line"; "Second provenance line"]);
            demoPresentation.exportPage(page, folder.Folder, "multiline");
            testCase.verifyEqual(heading, "Synthetic fixture - Export probe");
            testCase.verifyEqual(caption, ["First provenance line"; "Second provenance line"; "Scalar provenance"]);
            scalar = imread(fullfile(folder.Folder, "scalar.png"));
            multiline = imread(fullfile(folder.Folder, "multiline.png"));
            testCase.verifyFalse(isequal(scalar, multiline));
            for name = ["scalar", "multiline"]
                file = fopen(fullfile(folder.Folder, name + ".pdf"), 'rb');
                testCase.assertGreaterThan(file, 0);
                closePDF = onCleanup(@() fclose(file));
                testCase.verifyEqual(char(fread(file, 5, 'uint8').'), '%PDF-');
                clear closePDF
            end

            function inspect(fig, ~)
                layout = findall(fig, 'Type','tiledlayout');
                heading = string(layout.Title.String);
                caption = reshape(string(layout.Subtitle.String), [], 1);
            end
        end

        function cvComplexityMatchesVerifiedFoldRecords(testCase)
            styles = demoPresentation.style();
            fields = ["NumFeatures", "NumClassifierParameters", "CombinedParameterCount"];
            fig = figure('Visible','off');
            testCase.addTeardown(@() delete(fig));
            for directory = [testCase.Baseline, testCase.Nested]
                run = loadCrossValidationRun(directory);
                page = demoPresentation.cvComplexityPage(run);
                clf(fig);
                layout = tiledlayout(fig, 1, 3);
                ax = [nexttile(layout), nexttile(layout), nexttile(layout)];
                page.Draw(ax);
                testCase.verifyEqual(page.Table.Method, styles.Names.');
                for k = 1:numel(fields)
                    testCase.verifyEqual(string(ax(k).XTickLabel(:)), styles.ShortNames.');
                    for m = 1:4
                        records = run.Records([run.Records.Method] == styles.Methods(m));
                        values = [records.(fields(k))];
                        mark = findobj(ax(k), 'Tag','cv-fold-range','XData',m);
                        testCase.assertNumElements(mark, 1);
                        testCase.verifyEqual(mark.YData, median(values));
                        testCase.verifyEqual(mark.YData-mark.YNegativeDelta, min(values));
                        testCase.verifyEqual(mark.YData+mark.YPositiveDelta, max(values));
                    end
                end
            end
        end

        function cvComplexityHandlesVaryingTiedZeroAndMissingCounts(testCase)
            run = loadCrossValidationRun(testCase.Baseline);
            run.Summary.FoldClassifierParameters = [2 4 9 4 NaN; 4 4 4 4 4; nan(1,5); 0 0 0 0 0];
            run.Summary = removevars(run.Summary, ["FoldCombinedParameters", "FoldNormalizationParameters"]);
            page = demoPresentation.cvComplexityPage(run);
            fig = figure('Visible','off');
            testCase.addTeardown(@() delete(fig));
            layout = tiledlayout(fig, 1, 3);
            ax = [nexttile(layout), nexttile(layout), nexttile(layout)];
            page.Draw(ax);
            marks = findobj(ax(2), 'Tag','cv-fold-range');
            testCase.verifyNumElements(marks, 3);
            first = findobj(marks, 'XData', 1);
            tied = findobj(marks, 'XData', 2);
            zero = findobj(marks, 'XData', 4);
            testCase.verifyEqual([first.YData tied.YData zero.YData], [4 4 0]);
            testCase.verifyEqual([first.YNegativeDelta first.YPositiveDelta], [2 5]);
            testCase.verifyEqual([tied.YNegativeDelta tied.YPositiveDelta], [0 0]);
            testCase.verifyEqual(ax(2).YScale, 'linear');
            testCase.verifyEmpty(findobj(ax(3), 'Tag','cv-fold-range'));
            testCase.verifyEqual(page.Table.("Combined parameters"), repmat("Unavailable", 4, 1));
        end

        function completedSyntheticIndependentChartsCarryOnlySafeProvenance(testCase)
            attempt = run_independent_testing(testCase.Final, testCase.Testing, ...
                GeneratePlots=false, OutputDirectory=fullfile(testCase.Work, "export-test"));
            config = testCase.options();
            config.IndependentAttempt = attempt.OutputDirectory;
            config.TestingPath = fullfile(testCase.Work, "absent-holdout");
            [~, results] = capturedDemo("complete", config);
            pages = demoPresentation.evaluationPages(results.Independent, "independent");
            for page = pages(~arrayfun(@(p) isempty(p.Draw), pages))
                testCase.verifyTrue(startsWith(page.ExportTitle, "Synthetic independent testing"));
                testCase.verifyTrue(any(contains(page.Note, results.Independent.NumEvaluationSamples + " evaluated images")));
                testCase.verifyFalse(any(contains(page.Note, results.Independent.TestingPath)));
            end
        end

        function optionSevenExposesBothComplexityPages(testCase)
            config = testCase.options();
            config.ShowFigures = true;
            config.DiscoverDefaultRuns = false;
            capture = @() findall(groot, 'Type', 'figure', 'Name', 'Inspect cross-validation');
            testCase.addTeardown(@() delete(capture()));
            [~, result] = scriptedMenu(config, ["7", "3", "0"]);
            testCase.assertEqual(result.LastResult.Baseline.OutputDirectory, testCase.Baseline);
            fig = capture();
            testCase.assertNumElements(fig, 1);
            fig.Visible = 'off';
            selector = findall(fig, 'Tag','demo-page-selector');
            for stage = ["Baseline", "Nested"]
                selector.Value = stage + " CV Model Complexity";
                selector.ValueChangedFcn(selector, []);
                testCase.verifyNumElements(findall(fig, 'Tag','cv-fold-range'), 12);
            end
        end

        function plottedCVValuesFollowSavedRecords(testCase)
            run = loadCrossValidationRun(testCase.Baseline);
            run.Context = "Synthetic CV";
            pages = demoPresentation.evaluationPages(run, "Baseline");
            fig = figure('Visible','off');
            testCase.addTeardown(@() delete(fig));
            layout = tiledlayout(fig, 2, 2);
            ax = [nexttile(layout), nexttile(layout), nexttile(layout), nexttile(layout)];
            pages(1).Draw(ax(1:2));
            styles = demoPresentation.style();
            testCase.verifyEqual(styles.Methods, run.Methods);
            accuracy = findobj(ax(1), 'Type', 'bar');
            auc = findobj(ax(2), 'Type', 'bar');
            testCase.verifyEqual(accuracy.YData(:), 100*run.Summary.MeanAccuracy);
            testCase.verifyEqual(auc.YData(:), run.Summary.MeanAUC);
            testCase.verifyEqual(accuracy.CData, styles.Colors);
            testCase.verifyEqual(ax(1).YLim, [0 100]);
            testCase.verifyEqual(ax(2).YLim, [0 1]);
            variation = findall(ax(1), 'Type', 'errorbar');
            testCase.verifyEqual(variation.YPositiveDelta(:), 100*std(run.Summary.FoldAccuracy,0,2));
            for k = 1:4
                cla(ax(k), 'reset');
            end
            pages(3).Draw(ax);
            for k = 1:4
                rows = run.Records([run.Records.Method] == styles.Methods(k));
                expected = sum(reshape([rows.ConfusionMatrix], 2, 2, []), 3);
                image = findobj(ax(k), 'Type', 'image');
                testCase.verifyEqual(image.CData, expected);
                testCase.verifyEqual(ax(k).YDir, 'reverse');
                testCase.verifyEqual(string(ax(k).XLabel.String), "Predicted class");
                testCase.verifyEqual(string(ax(k).YLabel.String), "Actual class");
            end
            for k = 1:2
                cla(ax(k), 'reset');
            end
            pages(5).Draw(ax(1:2));
            bars = findobj(ax(2), 'Type', 'bar');
            testCase.verifyEqual(bars(1).YData(:), 1000*run.Summary.MeanMedianPipelineInferenceSeconds);
            testCase.verifyEqual(bars(2).YData(:), 1000*run.Summary.MeanMedianClassifierInferenceSeconds);
        end

        function tiedAndMissingMetricsRemainUnchanged(testCase)
            fig = figure('Visible','off');
            testCase.addTeardown(@() delete(fig));
            ax = axes(fig);
            values = [0.75; 0.75; NaN; 0.75];
            demoPresentation.methodBars(ax, values, "AUC", [0 1]);
            art = findobj(ax, 'Type', 'bar');
            testCase.verifyEqual(art.YData(:), values);
            testCase.verifyEqual(ax.YLim, [0 1]);
            cla(ax, 'reset');
            demoPresentation.methodBars(ax, NaN(4,1), "Inference");
            testCase.verifyEmpty(findobj(ax, 'Type', 'bar'));
            testCase.verifyNotEmpty(findobj(ax, 'Type', 'text', 'String', 'Inference unavailable'));
        end

        function modelChartsUseVerifiedCountsAndFileSizes(testCase)
            config = testCase.options();
            [~, view] = capturedDemo("models", config);
            pipelines = loadFinalModels(testCase.Final);
            pages = demoPresentation.modelPages(view.Final, pipelines);
            fig = figure('Visible','off');
            testCase.addTeardown(@() delete(fig));
            layout = tiledlayout(fig, 1, 3);
            ax = [nexttile(layout), nexttile(layout), nexttile(layout)];
            pages(1).Draw(ax);
            bars = findobj(ax(1), 'Type', 'bar');
            testCase.verifyEqual(bars.YData(:), view.Final.Summary.NumFeatures);
            bars = findobj(ax(2), 'Type', 'bar');
            testCase.verifyEqual(bars(1).YData(:), view.Final.Summary.CombinedParameterCount);
            testCase.verifyEqual(bars(2).YData(:), view.Final.Summary.NumClassifierParameters);
            bars = findobj(ax(3), 'Type', 'bar');
            files = arrayfun(@(method) dir(fullfile(testCase.Final, "models", method + ".mat")), ...
                view.Final.Summary.Method);
            testCase.verifyEqual(bars.YData(:), [files.bytes].'/1024);
            testCase.verifyEmpty(pages(3).Draw);
            testCase.verifyTrue(contains(pages(3).Note, "Unavailable"));
        end

        function projectionDiagnosticsCheckFingerprintAndChecksum(testCase)
            config = testCase.menuOptions("projection-diagnostics");
            [~, menu] = scriptedMenu(config, ["3", "4", "0"]);
            testCase.verifyTrue(isfield(menu.LastResult, 'LDA'));
            run = loadCrossValidationRun(testCase.Baseline);
            identity = struct('Digest', run.Metadata.Dataset.DecodedSHA256, 'SampleCount', run.Metadata.Dataset.NumImages);
            [pca, note] = demoPresentation.diagnosticStore("load", config.OutputDirectory, "pca", identity);
            testCase.assertNotEmpty(pca, note);
            testCase.verifySize(pca.Coordinates, [identity.SampleCount 2]);
            [lda, note] = demoPresentation.diagnosticStore("load", config.OutputDirectory, "lda", identity);
            testCase.assertNotEmpty(lda, note);
            testCase.verifySize(lda.Coordinates, [identity.SampleCount 1]);
            alien = identity;
            alien.Digest = repmat('a', 1, 64);
            [unknown, note] = demoPresentation.diagnosticStore("load", config.OutputDirectory, "pca", alien);
            testCase.verifyEmpty(unknown);
            testCase.verifyTrue(contains(note, "another training dataset"));
            files = dir(fullfile(config.OutputDirectory, "diagnostics", "pca-*", "projection.mat"));
            writelines("invalid fixture", fullfile(files.folder, files.name));
            [invalid, note] = demoPresentation.diagnosticStore("load", config.OutputDirectory, "pca", identity);
            testCase.verifyEmpty(invalid);
            testCase.verifyTrue(contains(note, "corrupt"));
        end

        function dashboardBrowsesOfflineAndHandlesImageSelection(testCase)
            config = testCase.options();
            config.TrainingPath = fullfile(testCase.Work, "absent-training");
            config.TestingPath = fullfile(testCase.Work, "absent-holdout");
            config.OutputDirectory = fullfile(testCase.Work, "dashboard-output");
            config.ShowFigures = true;
            config.Verbosity = "summary";
            config.ImagePicker = @pick;
            count = 0;
            tag = 'gender-recognition-dashboard';
            testCase.addTeardown(@() delete(findall(groot,'Type','figure','Tag',tag)));
            files = testCase.fileList();
            profile clear
            profile on
            stop = onCleanup(@() profile('off'));
            [~, result] = capturedDemo("complete", config);
            first = findall(groot,'Type','figure','Tag',tag);
            testCase.assertNumElements(first, 1);
            first.Visible = 'off';
            group = findall(first,'Type','uitabgroup');
            tabs = group.Children;
            testCase.verifyEqual(string({tabs.Title}), ["Overview","Feature Extraction", ...
                "Baseline Cross-Validation","Nested Cross-Validation","Final Models", ...
                "Single Image Prediction","Independent Testing"]);
            for tab = tabs(:).'
                group.SelectedTab = tab;
                group.SelectionChangedFcn(group, struct('NewValue',tab));
                testCase.verifyEmpty(findall(tab, 'Tag', 'demo-render-error'), tab.Title);
            end
            nestedViews = findall(tabs(4), 'Tag','demo-page-selector');
            testCase.verifyTrue(any(string(nestedViews.Items) == "Inner-fold candidate performance"));
            for tab = tabs(3:4).'
                charts = findall(tab, 'Tag','demo-page-selector');
                testCase.verifyTrue(any(string(charts.Items) == "Model Complexity"));
                charts.Value = 'Model Complexity';
                charts.ValueChangedFcn(charts, []);
                testCase.verifyNumElements(findall(tab, 'Tag','cv-fold-range'), 12);
            end
            selector = findall(tabs(2), 'Tag','demo-page-selector');
            selector.Value = 'PCA class projections';
            selector.ValueChangedFcn(selector, []);
            missing = findall(tabs(2), 'Type','uitextarea');
            testCase.verifyTrue(contains(string(missing.Value), "option 3"));
            testCase.verifyEqual(result.Independent.Status, "unavailable");
            testCase.verifyEqual(testCase.fileList(), files);
            info = profile('info');
            clear stop
            forbiddenFunctions = ["fitPCA", "fitLDA", "fitPipeline", "benchmarkPipelineFit", ...
                "benchmarkPipelineInference", "selectPipelineConfig", "crossValidatePipelines", "run_independent_testing"];
            testCase.verifyFalse(any(contains(string({info.FunctionTable.FunctionName}), forbiddenFunctions)));

            select = findall(tabs(6), 'Tag', 'demo-select-image');
            notes = findall(tabs(6), 'Tag', 'demo-image-status');
            select.ButtonPushedFcn(select, []);
            testCase.verifyTrue(contains(string(notes.Text), "cancelled"));
            select.ButtonPushedFcn(select, []);
            testCase.verifyTrue(contains(string(notes.Text), "Could not read"));
            select.ButtonPushedFcn(select, []);
            predictions = findall(tabs(6), 'Tag', 'demo-image-predictions');
            testCase.verifySize(predictions.Data, [4 4]);
            testCase.verifyEqual(predictions.Data.("Score type"), ["Bayes log-posterior odds"; ...
                "Bayes log-posterior odds"; "MLP logit"; "MLP logit"]);
            testCase.verifyNumElements(findall(tabs(6), 'Type', 'image'), 2);
            [~, ~] = capturedDemo("complete", config);
            second = findall(groot,'Type','figure','Tag',tag);
            testCase.verifyFalse(isvalid(first));
            testCase.assertNumElements(second, 1);
            close(second);
            testCase.verifyEmpty(findall(groot,'Type','figure','Tag',tag));

            function file = pick(~, ~)
                count = count + 1;
                paths = ["", fullfile(testCase.Work, "bad-image.png"), testCase.Image];
                file = paths(count);
            end
        end

        function verbosityControlsTextWithIdenticalReturnedData(testCase)
            config = testCase.options();
            config.Verbosity = "summary";
            [summary, concise] = capturedDemo("quick", config);
            config.Verbosity = "detailed";
            [details, detailed] = capturedDemo("quick", config);
            config.Verbosity = "debug";
            [diagnostics, debug] = capturedDemo("quick", config);
            testCase.verifyEqual(concise, detailed);
            testCase.verifyEqual(debug, detailed);
            testCase.verifyFalse(contains(summary, "CombinedParameters"));
            testCase.verifyFalse(contains(summary, "Local bundle:"));
            testCase.verifyTrue(contains(details, "frozen settings"));
            testCase.verifyTrue(contains(diagnostics, "SHA-256:"));
            testCase.verifyGreaterThan(strlength(string(details)), strlength(string(summary)));
        end

        function invalidOptionalSearchLeavesOuterResultsAvailable(testCase)
            config = testCase.menuOptions("optional-search");
            config.NestedRun = fullfile(testCase.Work, "nested-with-damaged-search");
            config.Verbosity = "detailed";
            copyRun(testCase.Nested, config.NestedRun);
            searchPath = fullfile(config.NestedRun, "hyperparameter-search.json");
            writelines("not valid JSON", searchPath);
            [log, menu] = scriptedMenu(config, ["6", "1", "0"]);
            testCase.verifyTrue(contains(log, "Optional hyperparameter search evidence is invalid"));
            testCase.verifyEqual(menu.LastResult.Nested.Summary, loadCrossValidationRun(testCase.Nested).Summary);
            delete(searchPath);
            [log, menu] = scriptedMenu(config, ["6", "1", "0"]);
            testCase.verifyTrue(contains(log, "Optional hyperparameter-search.json is missing"));
            testCase.verifyEqual(menu.LastResult.Nested.Status, "complete");
        end
    end

    methods (Access = private)
        function config = options(testCase)
            config = struct('TrainingPath', testCase.Training, 'BaselineRun', testCase.Baseline, ...
                'NestedRun', testCase.Nested, 'FinalRun', testCase.Final, ...
                'OutputDirectory', testCase.Output, 'Synthetic', true);
        end

        function names = fileList(testCase)
            entries = dir(fullfile(testCase.Work, '**', '*'));
            names = sort(string(fullfile({entries.folder}, {entries.name})));
        end

        function config = menuOptions(testCase, output)
            config = struct('TrainingPath', testCase.Training, 'TestingPath', testCase.Testing, ...
                'OutputDirectory', fullfile(testCase.Work, output), 'Synthetic', true, ...
                'DiscoverDefaultRuns', false, 'ShowFigures', false);
        end
    end
end

function [output, result] = scriptedMenu(config, choices)
index = 0;
args = namedargs2cell(config);
output = evalc('result = run_demo("menu", args{:}, MenuInput=@readNext);');

    function value = readNext(prompt)
        index = index + 1;
        assert(index <= numel(choices), 'Test input exhausted at "%s".', prompt);
        value = choices(index);
    end
end

function copyRun(source, destination)
parent = fileparts(destination);
if ~isfolder(parent)
    mkdir(parent);
end
copyfile(source, destination);
end

function linkRecommendation(directory, frozen, recommendation)
frozenPath = fullfile(directory, "frozen-configurations.json");
manifestPath = fullfile(directory, "model-manifest.json");
manifest = jsondecode(fileread(manifestPath));
frozen.SelectionProvenance.RecommendationFileSHA256 = finalInternal.checksum(recommendation, true);
writelines(jsonencode(frozen), frozenPath);
manifest.FrozenFileSHA256 = finalInternal.checksum(frozenPath, true);
manifest.SelectionProvenance = frozen.SelectionProvenance;
writelines(jsonencode(manifest), manifestPath);
end

function config = nestedConfig(config)
config.Mode = "nested";
config.Pipeline.PCA.NumComponents = 3;
for key = ["pca_bayes", "lda_bayes", "pca_mlp", "lda_mlp"]
    config.Search.Candidates.(key) = {};
end
end

function changePixel(path)
pixels = imread(path);
pixels(1) = bitxor(pixels(1), uint8(1));
imwrite(pixels, path);
end

function makeDirectoryLink(testCase, link, target)
testCase.assertFalse(isfolder(link) || isfile(link), "Link fixture already exists: " + link);
if ispc
    [status, output] = system(sprintf('mklink /J "%s" "%s"', link, target));
    testCase.assumeEqual(status, 0, "Directory junction unavailable: " + string(output));
else
    [status, output] = system(sprintf('ln -s "%s" "%s"', target, link));
    testCase.assumeEqual(status, 0, "Directory symbolic link unavailable: " + string(output));
end
testCase.addTeardown(@() java.nio.file.Files.delete(java.io.File(char(link)).toPath()));
end

function [output, result] = capturedDemo(action, config)
args = namedargs2cell(config);
operation = @() run_demo(action, args{:}); %#ok<NASGU> Used by evalc.
[output, result] = evalc('operation()');
end
