classdef TestOptimizedLDAMLP < matlab.unittest.TestCase
    % Synthetic tests for the isolated optimized LDA + MLP experiment (Issue #50).

    properties
        Folder
        Images
        Labels
        Subjects
        Spec
    end

    methods (TestClassSetup)
        function addExperimentPath(testCase)
            root = fileparts(fileparts(mfilename('fullpath')));
            folder = fullfile(root, 'experiments', 'optimized_lda_mlp');
            addpath(folder);
            testCase.addTeardown(@() rmpath(folder));
        end

        function createData(testCase)
            testCase.Folder = string(tempname);
            optlda.syntheticDataset(fullfile(testCase.Folder, "train"), 10, 5);
            testCase.addTeardown(@() rmdir(testCase.Folder, 's'));
            [testCase.Images, testCase.Labels, testCase.Subjects] = ...
                optlda.loadLabeledFolder(fullfile(testCase.Folder, "train"));
            testCase.Spec = tinySpec();
        end
    end

    methods (Test)
        function loadsLabelsFromFilenamesWithDynamicSize(testCase)
            for subjects = [5 7]
                folder = fullfile(testCase.Folder, "size" + subjects);
                optlda.syntheticDataset(folder, subjects, 3);
                [images, y, ids, info] = optlda.loadLabeledFolder(folder);
                testCase.verifyNumElements(images, 4 * subjects);
                testCase.verifyEqual(info.ClassCounts, [2 * subjects 2 * subjects]);
                testCase.verifyEqual(info.ImagesPerSubject, 2);
                testCase.verifyTrue(all(y(startsWith(ids, "woman_")) == 1));
                testCase.verifyTrue(all(y(startsWith(ids, "man_")) == 0));
            end
        end

        function decodesJpegInMemoryWithoutTouchingFiles(testCase)
            folder = fullfile(testCase.Folder, "jpeg");
            mkdir(folder);
            imwrite(uint8(magic(16)), fullfile(folder, "man_1_1.jpg"));
            imwrite(uint8(255 - magic(16)), fullfile(folder, "woman_2_1.jpg"));
            before = dir(folder);
            [images, y, ids, info] = optlda.loadLabeledFolder(folder);
            testCase.verifyEqual(y, [0; 1]);
            testCase.verifyEqual(ids, ["man_1"; "woman_2"]);
            testCase.verifyEqual(info.Formats, ".jpg");
            testCase.verifyNumElements(images, 2);
            testCase.verifyEqual(string({dir(folder).name}), string({before.name}));
        end

        function originalPreprocessingMatchesProjectAndIsPerImage(testCase)
            prep = optlda.originalConfig().Preprocessing;
            project = transformImages(fitPreprocessor(testCase.Images), testCase.Images);
            X = optlda.preprocess(testCase.Images, prep);
            testCase.verifyEqual(X, project);
            for photometric = ["none", "zscore", "histeq", "clahe", "tantriggs"]
                variant = prep;
                variant.ImageSize = [16 16];
                variant.Photometric = photometric;
                variant.CropFraction = 0.8;
                variant.Mask = "ellipse";
                full = optlda.preprocess(testCase.Images, variant);
                subset = optlda.preprocess(testCase.Images([3 1]), variant);
                testCase.verifySize(full, [numel(testCase.Images) 256]);
                testCase.verifyTrue(all(isfinite(full), 'all'));
                testCase.verifyEqual(subset, full([3 1], :), 'AbsTol', 1e-12, photometric);
            end
        end

        function representationIsOneDimensionalAndCrossFitted(testCase)
            X = optlda.preprocess(testCase.Images, testCase.Spec.Original.Preprocessing);
            config = testCase.Spec.Original;
            config.FeatureNormalization = "pixel-zscore";
            config.FeatureFitting.Mode = "cross-fitted";
            rep = optlda.fitRepresentation(X, testCase.Labels, testCase.Subjects, config);
            testCase.verifySize(optlda.projectFeatures(rep, X), [numel(testCase.Labels) 1]);
            testCase.verifyEqual(rep.LDA.NumFeatures, 1);
            for k = unique(rep.CrossFitFolds).'
                held = rep.CrossFitFolds == k;
                testCase.verifyEmpty(intersect(testCase.Subjects(held), testCase.Subjects(~held)));
                manual = config;
                manual.FeatureFitting.Mode = "in-sample";
                other = optlda.fitRepresentation(X(~held, :), testCase.Labels(~held), testCase.Subjects(~held), manual);
                testCase.verifyEqual(rep.TrainingScores(held), optlda.projectFeatures(other, X(held, :)), 'AbsTol', 1e-10);
            end
        end

        function customTrainerMatchesProjectMLP(testCase)
            stream = RandStream('mt19937ar', 'Seed', 3);
            Z = randn(stream, 40, 1);
            y = double(Z + 0.5 * randn(stream, 40, 1) > 0);
            options = optlda.originalConfig().MLP;
            options.MaxEpochs = 25;
            project = optlda.trainMLP(Z, y, [], options);
            custom = optlda.trainMLP(Z, y, [], options, true);
            testCase.verifyEqual(project.Implementation, "project-fitMLP");
            testCase.verifyEqual(custom.Implementation, "custom");
            testCase.verifyEqual(optlda.mlpLogits(custom, Z), optlda.mlpLogits(project, Z), 'AbsTol', 1e-9);
            testCase.verifyEqual(custom.TrainingLossHistory, project.TrainingLossHistory, 'AbsTol', 1e-10);
            testCase.verifyEqual(custom.NumClassifierParameters, 49);
        end

        function gradientsMatchCentralDifferences(testCase)
            stream = RandStream('mt19937ar', 'Seed', 8);
            Z = randn(stream, 9, 1);
            y = double(rand(stream, 9, 1) > 0.5);
            W = {randn(stream, 1, 3), randn(stream, 3, 2), randn(stream, 2, 1)};
            b = {randn(stream, 1, 3), randn(stream, 1, 2), randn(stream, 1, 1)};
            for activation = ["tanh", "relu", "leakyrelu", "sigmoid"]
                for loss = ["bce", "mse"]
                    [~, gW] = optlda.mlpObjective(Z, y, W, b, activation, loss, 0.01);
                    h = 1e-6;
                    for l = 1:3
                        for i = 1:numel(W{l})
                            Wp = W; Wp{l}(i) = Wp{l}(i) + h;
                            Wm = W; Wm{l}(i) = Wm{l}(i) - h;
                            fp = optlda.mlpObjective(Z, y, Wp, b, activation, loss, 0) + 0.005 * sum(cellfun(@(w) sum(w(:) .^ 2), Wp));
                            fm = optlda.mlpObjective(Z, y, Wm, b, activation, loss, 0) + 0.005 * sum(cellfun(@(w) sum(w(:) .^ 2), Wm));
                            testCase.verifyEqual(gW{l}(i), (fp - fm) / (2 * h), 'AbsTol', 1e-6, ...
                                activation + "/" + loss);
                        end
                    end
                end
            end
        end

        function extendedTrainersLearnAndStayFinite(testCase)
            stream = RandStream('mt19937ar', 'Seed', 4);
            Z = [randn(stream, 30, 1) - 2; randn(stream, 30, 1) + 2] * 1e3;
            y = [zeros(30, 1); ones(30, 1)];
            subjects = "s" + string(ceil((1:60).' / 2));
            base = optlda.originalConfig().MLP;
            base.MaxEpochs = 60;
            variants = {struct('Activation', "relu", 'Loss', "mse"), struct('Optimizer', "adam"), ...
                struct('LRSchedule', "cosine", 'Initialization', "he"), struct('EarlyStopping', true, 'Patience', 5), ...
                struct('EnsembleSize', 3, 'HiddenLayerSizes', [8 4])};
            for k = 1:numel(variants)
                options = optlda.mergeConfig(base, variants{k});
                model = optlda.trainMLP(Z, y, subjects, options);
                logits = optlda.mlpLogits(model, Z);
                testCase.verifyTrue(all(isfinite(logits)));
                testCase.verifyGreaterThanOrEqual(mean((logits > 0) == y), 0.9);
            end
            model = optlda.trainMLP(Z, y, subjects, optlda.mergeConfig(base, variants{4}));
            testCase.verifyLessThan(model.NumFitSamples, 60);
            testCase.verifyTrue(isfinite(model.BestEpoch));
        end

        function thresholdSelectionIsDeterministic(testCase)
            y = [0; 0; 0; 1; 1; 1];
            logits = [-3; -2; 1; 2; 3; 4];
            [t, best] = optlda.selectThreshold(y, logits, "accuracy");
            testCase.verifyEqual(t, 1.5);
            testCase.verifyEqual(best, 1);
            testCase.verifyEqual(optlda.selectThreshold(y, logits, "default"), 0);
            testCase.verifyEqual(optlda.selectThreshold(y, logits, "youden"), ...
                optlda.selectThreshold(y, logits, "balanced-accuracy"));
            % Equally good thresholds: the one closest to probability 0.5 wins.
            testCase.verifyEqual(optlda.selectThreshold([0; 1], [-5; 5], "accuracy"), 0);
        end

        function rankingFollowsThePreRegisteredRule(testCase)
            row = @(correct, sd, auc, params) struct('Valid', true, 'Correct', correct, ...
                'StdAccuracy', sd, 'MeanAUC', auc, 'ClassifierParameters', params);
            table = [row(10, 0.1, 0.9, 49), row(11, 0.2, 0.8, 99), row(11, 0.1, 0.8, 99), ...
                row(11, 0.1, 0.9, 99), row(11, 0.1, 0.9, 25), row(11, 0.1, 0.9, 25)];
            table(1).Valid = false;
            [selected, order] = optlda.rankCandidates(table);
            testCase.verifyEqual(selected, 5);
            testCase.verifyEqual(order, [5 6 4 3 2]);
        end

        function searchIsDeterministicAndBlindToHeldOutRows(testCase)
            store = optlda.featureStore(testCase.Images);
            outer = createFolds(testCase.Labels, testCase.Subjects, testCase.Spec.OuterPartition);
            rows = outer(1).TrainIndices;
            held = outer(1).ValidationIndices;
            inner = createFolds(testCase.Labels(rows), testCase.Subjects(rows), testCase.Spec.InnerPartition);
            stages = testCase.Spec.Ablations(end).Stages;
            first = optlda.innerSearch(store, testCase.Labels, testCase.Subjects, rows, inner, testCase.Spec, stages);
            images = testCase.Images;
            images(held) = cellfun(@(I) 255 - I, images(held), 'UniformOutput', false);
            labels = testCase.Labels;
            labels(held) = 1 - labels(held);
            altered = optlda.innerSearch(optlda.featureStore(images), labels, testCase.Subjects, rows, inner, ...
                testCase.Spec, stages);
            testCase.verifyEqual(altered.SelectedConfiguration, first.SelectedConfiguration);
            testCase.verifyEqual(altered.ThresholdLogit, first.ThresholdLogit);
            testCase.verifyEqual(altered.OOFLogits, first.OOFLogits);
        end

        function nestedFoldsAreSubjectDisjointAndComplete(testCase)
            store = optlda.featureStore(testCase.Images);
            ablation = testCase.Spec.Ablations(end);
            result = optlda.nestedCV(store, testCase.Labels, testCase.Subjects, testCase.Spec, ablation);
            seen = zeros(size(testCase.Labels));
            for f = 1:numel(result.Folds)
                fold = result.Folds(f);
                testCase.verifyEmpty(intersect(fold.TrainIndices, fold.ValidationIndices));
                testCase.verifyEmpty(intersect(testCase.Subjects(fold.TrainIndices), testCase.Subjects(fold.ValidationIndices)));
                testCase.verifyEqual(fold.ValidationLabels, testCase.Labels(fold.ValidationIndices));
                for k = 1:numel(fold.InnerFolds)
                    inner = fold.InnerFolds(k);
                    testCase.verifyEmpty(intersect(testCase.Subjects(fold.TrainIndices(inner.TrainIndices)), ...
                        testCase.Subjects(fold.TrainIndices(inner.ValidationIndices))));
                end
                seen(fold.ValidationIndices) = seen(fold.ValidationIndices) + 1;
            end
            testCase.verifyEqual(seen, ones(size(seen)));
            testCase.verifyEqual(result.Pooled.NumSamples, numel(testCase.Labels));
        end

        function wrapperReproducesProjectLDAMLP(testCase)
            spec = optlda.protocol("smoke");
            store = optlda.featureStore(testCase.Images);
            r = optlda.reproduceOriginal(testCase.Images, store, testCase.Labels, testCase.Subjects, spec);
            testCase.verifyTrue(r.Identical);
            testCase.verifyEqual(r.MaxAbsLogitDifference, 0);
        end

        function frozenModelReloadsAndPredictsIdentically(testCase)
            config = testCase.Spec.Original;
            config.MLP = optlda.mergeConfig(config.MLP, struct('Activation', "relu", 'EnsembleSize', 2));
            X = optlda.preprocess(testCase.Images, config.Preprocessing);
            model = optlda.fitModel(X, testCase.Labels, testCase.Subjects, config, 0.25);
            again = optlda.fitModel(X, testCase.Labels, testCase.Subjects, config, 0.25);
            path = fullfile(testCase.Folder, "model.mat");
            save(path, 'model');
            loaded = load(path, 'model');
            [labels, logits] = optlda.predictImages(loaded.model, testCase.Images);
            [labels2, logits2] = optlda.predictModel(again, X);
            testCase.verifyEqual(logits, logits2);
            testCase.verifyEqual(labels, double(logits > 0.25));
            testCase.verifyEqual(labels2, labels);
        end

        function testingRequiresAnIntactFrozenModel(testCase)
            run = optlda.newRunDirectory(fullfile(testCase.Folder, "results"));
            testCase.verifyError(@() optlda.testFrozen(run, fullfile(testCase.Folder, "train")), ...
                'optlda:ModelNotFrozen');
            folders = optlda.runFolders(run);
            model = struct('Configuration', testCase.Spec.Original); %#ok<NASGU>
            save(fullfile(folders.finalModel, "model.mat"), 'model');
            finalInternal.writeJSON(fullfile(folders.finalModel, "frozen-configuration.json"), ...
                struct('ModelSHA256', repmat('0', 1, 64), 'FrozenUTC', "2000-01-01T00:00:00.000Z"));
            testCase.verifyError(@() optlda.testFrozen(run, fullfile(testCase.Folder, "train")), ...
                'optlda:FrozenModelChanged');
            testCase.verifyError(@() optlda.testFrozen(run, fullfile(testCase.Folder, "train"), ...
                EvaluationMode="official"), 'optlda:FrozenModelChanged');
        end

        function runDirectoriesAreNewAndIsolated(testCase)
            root = fullfile(testCase.Folder, "results");
            a = optlda.newRunDirectory(root);
            b = optlda.newRunDirectory(root);
            testCase.verifyNotEqual(a, b);
            testCase.verifyTrue(startsWith(a, root) && startsWith(b, root));
            folders = optlda.runFolders(a);
            testCase.verifyTrue(isfolder(folders.finalModel) && isfolder(folders.testing));
        end

        function protocolIsFixedAndExistingDefaultsUnchanged(testCase)
            testCase.verifyEqual(optlda.protocol("full"), optlda.protocol("full"));
            spec = optlda.protocol("full");
            testCase.verifyNumElements(spec.Stages(4).Candidates, 41);
            testCase.verifyEqual(spec.OuterPartition, struct('NumFolds', 5, 'RandomSeed', 42, 'GroupBySubject', true));
            % The four project pipelines keep their documented defaults and order.
            config = defaultPipelineConfig();
            testCase.verifyEqual(pipelineMethods(), ["pca-bayes", "lda-bayes", "pca-mlp", "lda-mlp"]);
            testCase.verifyEqual(config.LDA.Regularization, 1e-2);
            testCase.verifyEqual(config.MLP, struct('HiddenLayerSizes', 16, 'Activation', "tanh", ...
                'LearningRate', 0.01, 'Momentum', 0.9, 'MaxEpochs', 300, 'BatchSize', 16, ...
                'L2Regularization', 1e-4, 'Standardize', true, 'RandomSeed', 42));
            testCase.verifyEqual(config.Preprocessing.ImageSize, [64 64]);
            testCase.verifyEqual(config.PCA.NumComponents, 40);
        end

        function pairedComparisonCountsDiscordantPairs(testCase)
            y = [0; 0; 1; 1; 0; 1];
            a = [0; 1; 1; 0; 0; 1];
            b = [0; 0; 1; 1; 0; 1];
            spec = optlda.protocol("smoke");
            spec.Statistics.BootstrapReplicates = 200;
            c = optlda.pairedComparison(y, a, b, a - 0.5, b - 0.5, ["s1"; "s1"; "s2"; "s2"; "s3"; "s3"], spec);
            testCase.verifyEqual([c.OnlyACorrect c.OnlyBCorrect c.AdditionalCorrect], [0 2 2]);
            testCase.verifyEqual(c.McNemarExactP, 0.5, 'AbsTol', 1e-12);
            testCase.verifyEqual(numel(c.AccuracyDifferenceCI), 2);
        end
    end
end

function spec = tinySpec
% A fast protocol for tests: 8x8 images, short training, two candidates per stage.
spec = optlda.protocol("smoke");
spec.Original.Preprocessing.ImageSize = [8 8];
spec.Original.MLP.MaxEpochs = 15;
spec.Stages(4).Candidates = {struct(), struct('MLP', struct('HiddenLayerSizes', 4, 'Activation', "relu", 'MaxEpochs', 15))};
spec.Stages(5).Candidates = {struct(), struct('MLP', struct('EarlyStopping', true, 'Patience', 3))};
end
