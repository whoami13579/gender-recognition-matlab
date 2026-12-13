classdef TestOfflineFrozenModels < matlab.unittest.TestCase
    properties
        Bundles = struct()
    end

    properties (TestParameter)
        Profile = struct('Official', "official", 'General', "general")
    end

    methods (TestClassSetup)
        function prepareVerifiedBundles(t)
            fixture = t.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            root = string(fixture.Folder);
            for profile = ["official", "general"]
                training = fullfile(root, profile, "training");
                mkdir(training);
                if profile == "official"
                    stream = RandStream('mt19937ar', 'Seed', 124);
                    for label = ["man", "woman"]
                        for subject = 1:50
                            for view = 1:2
                                pixels = uint8(randi(stream, [10 170], 8, 8));
                                pixels = repmat(kron(pixels, ones(80, 'uint8')), 1, 1, 3);
                                imwrite(pixels, fullfile(training, label+"_"+subject+"_"+view+".png"));
                            end
                        end
                    end
                    run = run_final_training(training, TrainingProfile=profile, ...
                        OutputDirectory=fullfile(root, profile, "models"), ...
                        Benchmark=struct('WarmupRuns', 0, 'NumRepeats', 1));
                else
                    cvFixture(training);
                    config = struct('TrainingProfile', profile, ...
                        'OutputDirectory', fullfile(root, profile, "cv"), ...
                        'GeneratePlots', false, ...
                        'Benchmark', struct('WarmupRuns', 0, 'NumRepeats', 1), ...
                        'Pipeline', struct('MLP', struct('MaxEpochs', 2)));
                    for key = ["lda_mlp", "lda_bayes"]
                        config.Search.Candidates.(key) = {};
                    end
                    baseline = run_cross_validation(training, config);
                    config.Mode = "nested";
                    nested = run_cross_validation(training, config);
                    run = run_final_training(training, TrainingProfile=profile, ...
                        OutputDirectory=fullfile(root, profile, "models"), ...
                        BaselineRun=baseline.OutputDirectory, NestedRun=nested.OutputDirectory, ...
                        Benchmark=config.Benchmark);
                end
                % Only generated temporary fixtures are moved; real datasets are untouched.
                offline = training + "-offline";
                movefile(training, offline);
                t.Bundles.(profile) = struct('Run', run.OutputDirectory, 'Images', offline);
            end
        end
    end

    methods (Test)
        function explicitlySelectedOfflineModelEvaluates(t, Profile)
            [args, root, model] = offlineCase(t, Profile);
            before = snapshot(model);
            guards = blockTraining(root); %#ok<NASGU>
            [text, menu] = menuRun(args, ["12", "1", "2", "1", "0"]);
            t.verifySubstring(text, "Explicitly select a verified frozen model");
            t.assertTrue(isfield(menu.LastResult, 'Independent'), text);
            t.verifyEqual(menu.TrainingProfile, Profile);
            t.verifyEqual(menu.LastResult.Independent.Status, "complete");
            t.verifyEqual(menu.LastResult.Final.TrainingProfile, Profile);
            t.verifyFalse(menu.LastResult.Independent.OfficialEvaluation);
            t.verifyEqual(snapshot(model), before);
            t.verifyFalse(isfolder(args{2}));
        end

        function pinnedOfflineModelAndCancellation(t, Profile)
            [args, root, model] = offlineCase(t, Profile);
            guards = blockTraining(root); %#ok<NASGU>
            [text, cancelled] = menuRun(args, ["12", "0", "0"]);
            t.verifySubstring(text, "Cancelled. Returning to the main menu.");
            t.verifyEmpty(fieldnames(cancelled.LastResult));
            args = [args, {'FinalRun', model}];
            [text, menu] = menuRun(args, ["12", "2", "1", "0"]);
            t.assertTrue(isfield(menu.LastResult, 'Independent'), text);
            t.verifyEqual(menu.LastResult.Independent.Status, "complete");
        end

        function corruptModelAndMissingProvenanceAreRejected(t, Profile)
            [args, ~, model] = offlineCase(t, Profile);
            filename = fullfile(model, "models", "pca-bayes.mat");
            original = readBytes(filename);
            fid = fopen(filename, 'ab');
            fwrite(fid, uint8(1));
            fclose(fid);
            [text, menu] = menuRun(args, ["12", "0"]);
            t.verifyEmpty(fieldnames(menu.LastResult));
            t.verifySubstring(text, "checksum mismatch");
            writeBytes(filename, original);
            manifestPath = fullfile(model, "model-manifest.json");
            originalManifest = readBytes(manifestPath);
            manifest = jsondecode(fileread(manifestPath));
            if Profile == "official"
                manifest.TrainingProfile = "general";
            else
                manifest.TrainingProfile = "official";
            end
            writeBytes(manifestPath, unicode2native(jsonencode(manifest), 'UTF-8'));
            [text, menu] = menuRun(args, ["12", "0"]);
            t.verifyEmpty(fieldnames(menu.LastResult));
            t.verifySubstring(text, "Inconsistent model training provenance");
            writeBytes(manifestPath, originalManifest);
            index = fullfile(model, "training-content-index.mat");
            movefile(index, index+".unavailable");
            [text, menu] = menuRun(args, ["12", "0"]);
            t.verifyEmpty(fieldnames(menu.LastResult));
            t.verifySubstring(text, "training-content-index.mat");
        end

        function overlapAndTestingEligibilityRemainEnforced(t, Profile)
            [args, root, ~] = offlineCase(t, Profile);
            guards = blockTraining(root); %#ok<NASGU>
            testing = args{4};
            overlap = fullfile(testing, "man_99_1.png");
            imwrite(imread(fullfile(t.Bundles.(Profile).Images, "man_1_1.png")), overlap);
            [text, menu] = menuRun(args, ["12", "1", "2", "0"]);
            t.verifyEmpty(fieldnames(menu.LastResult));
            t.verifySubstring(text, "Exact decoded-pixel overlap");
            % Restore just this temporary testing image, then request ineligible Official testing.
            imwrite(uint8(reshape(101:200, 10, 10)), overlap);
            [text, menu] = menuRun(args, ["12", "1", "1", "0"]);
            t.verifyEmpty(fieldnames(menu.LastResult));
            t.verifySubstring(text, "genderRecognition:UnexpectedDatasetProfile");
            t.verifyFalse(isfolder(fullfile(root, "runs", "independent-test")));
            if Profile == "general"
                stream = RandStream('mt19937ar', 'Seed', 910);
                for label = ["man", "woman"]
                    for subject = 1:50
                        filename = fullfile(testing, label+"_"+(98+subject)+"_1.png");
                        imwrite(uint8(randi(stream, [1 254], 10, 10)), filename);
                    end
                end
                [text, menu] = menuRun(args, ["12", "1", "1", "0"]);
                t.verifyEmpty(fieldnames(menu.LastResult));
                t.verifySubstring(text, "General-trained models cannot claim Official testing");
            end
        end

        function presentButChangedTrainingIsNotOffline(t, Profile)
            [args, root, ~] = offlineCase(t, Profile);
            guards = blockTraining(root); %#ok<NASGU>
            training = args{2};
            copyfile(t.Bundles.(Profile).Images, training);
            filename = fullfile(training, "man_1_1.png");
            pixels = imread(filename);
            pixels(1) = bitxor(pixels(1), uint8(1));
            imwrite(pixels, filename);
            [text, menu] = menuRun(args, ["12", "0"]);
            t.verifyEmpty(fieldnames(menu.LastResult));
            t.verifySubstring(text, "No compatible saved");
        end

        function option14StillRejectsMissingTrainingReadOnly(t, Profile)
            [args, root, model] = offlineCase(t, Profile);
            before = snapshot(model);
            guards = blockTraining(root, true); %#ok<NASGU>
            args = [args, {'FinalRun', model}];
            [text, menu] = menuRun(args, ["14", "0"]);
            t.verifyEmpty(fieldnames(menu.LastResult));
            t.verifySubstring(text, "No compatible saved");
            t.verifyEqual(snapshot(model), before);
            t.verifyFalse(isfolder(fullfile(root, "runs", "general-evaluation")));
        end
    end
end

function [args, root, model] = offlineCase(t, profile)
fixture = t.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
root = string(fixture.Folder);
model = fullfile(root, "runs", "final-evaluation", "run-offline");
mkdir(fileparts(model));
copyfile(t.Bundles.(profile).Run, model);
testing = fullfile(root, "holdout");
mkdir(testing);
imwrite(uint8(reshape(101:200, 10, 10)), fullfile(testing, "man_99_1.png"));
args = {'TrainingPath', fullfile(root, "absent-training"), 'TestingPath', testing, ...
    'OutputDirectory', fullfile(root, "runs"), 'DiscoverDefaultRuns', false, ...
    'ShowFigures', false, 'Verbosity', "summary"};
end

function [text, menu] = menuRun(args, choices)
position = 0;
menu = struct();
text = evalc('invoke();');
    function invoke()
        menu = run_demo("menu", args{:}, MenuInput=@read);
    end
    function value = read(~)
        position = position + 1;
        assert(position <= numel(choices), 'offlineTest:UnexpectedPrompt', 'Unexpected menu prompt.');
        value = choices(position);
    end
end

function cleanup = blockTraining(root, blockTesting)
names = ["run_cross_validation", "run_final_training", "selectPipelineConfig"];
if nargin > 1 && blockTesting
    names(end+1) = "run_independent_testing";
end
folder = fullfile(root, "blocked");
mkdir(folder);
for name = names
    writelines(["function varargout = " + name + "(varargin)"; ...
        "error('offlineTest:Computation','Offline selection attempted training or search.');"; "end"], ...
        fullfile(folder, name+".m"));
end
addpath(folder, '-begin');
cleanup = onCleanup(@() rmpath(folder));
end

function rows = snapshot(root)
files = dir(fullfile(root, "**", "*"));
files = files(~[files.isdir]);
rows = strings(numel(files), 3);
for k = 1:numel(files)
    filename = string(fullfile(files(k).folder, files(k).name));
    rows(k,:) = [filename, finalInternal.checksum(filename, true), compose('%.17g', files(k).datenum)];
end
rows = sortrows(rows);
end

function bytes = readBytes(filename)
fid = fopen(filename, 'rb');
cleanup = onCleanup(@() fclose(fid));
bytes = fread(fid, Inf, '*uint8');
end

function writeBytes(filename, bytes)
fid = fopen(filename, 'wb');
cleanup = onCleanup(@() fclose(fid));
fwrite(fid, bytes, 'uint8');
end
