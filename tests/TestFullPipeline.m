classdef TestFullPipeline < matlab.unittest.TestCase
    methods (Test)
        function rebuildResumeReuseAndReplay(testCase)
            folder = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            root = string(folder.Folder);
            options = fixtureOptions(root);
            args = namedargs2cell(options);

            % Fail successive stages in one experiment, using the real algorithms up to each boundary.
            blocker = blockFunction(root, "selectPipelineConfig");
            testCase.verifyError(@() run_demo("full", args{:}), 'pipelineTest:Injected');
            first = latestManifest(options.OutputDirectory);
            testCase.verifyEqual(string(first.Stages(5).Status), "Failed");
            testCase.verifyEqual(string(first.Stages(4).Status), "Completed");
            clear blocker

            blocker = blockFunction(root, "run_final_training");
            testCase.verifyError(@() run_demo("full", args{:}, FullMode="resume"), 'pipelineTest:Injected');
            second = latestManifest(options.OutputDirectory);
            testCase.verifyEqual(first.Stages(4).Path, second.Stages(4).Path);
            testCase.verifyEqual(string(second.Stages(6).Status), "Failed");
            clear blocker

            mkdir(options.TestingPath);
            writelines("invalid inventory", fullfile(options.TestingPath, "invalid.txt"));
            testCase.verifyError(@() run_demo("full", args{:}, FullMode="resume"), ...
                invalidDatasetError(options.TestingPath));
            third = latestManifest(options.OutputDirectory);
            testCase.verifyEqual(string(third.Stages(7).Status), "Failed");
            testCase.verifyEqual(string(third.Stages(8).Status), "Pending");
            rmdir(options.TestingPath, 's');

            blocker = blockFunction(root, "plotCrossValidationComparison");
            testCase.verifyError(@() run_demo("full", args{:}, FullMode="resume"), 'pipelineTest:Injected');
            fourth = latestManifest(options.OutputDirectory);
            testCase.verifyEqual(string(fourth.Stages(8).Status), "Failed");
            testCase.verifyEqual(string(fourth.Stages(7).Status), "Skipped");
            clear blocker

            done = run_demo("full", args{:}, FullMode="resume");
            testCase.verifyEqual(done.Manifest.Status, "Completed");
            testCase.verifyEqual(done.Manifest.Stages(6).Path, string(third.Stages(6).Path));
            testCase.verifyNotEmpty(dir(fullfile(done.FigureDirectory, '**', '*.png')));
            testCase.verifyNotEmpty(dir(fullfile(done.FigureDirectory, '**', '*.pdf')));
            testCase.verifyEqual(done.Independent.Status, "unavailable");
            testCase.verifyTrue(isfile(fullfile(done.PipelineDirectory, 'pipeline-summary.json')));

            % No CV, fitting, or export is permitted on a warm run or during option 14.
            cv = blockFunction(root, "run_cross_validation");
            fit = blockFunction(root, "run_final_training");
            plot = blockFunction(root, "plotCrossValidationComparison");
            menu = run_demo("menu", args{:}, MenuInput=inputs(["16","3","","0"]));
            reused = menu.LastResult;
            testCase.verifyEqual([reused.Manifest.Stages(2:6).Status], repmat("Reused",1,5));
            testCase.verifyEqual(reused.FigureDirectory, done.FigureDirectory);
            replay = run_demo("menu", args{:}, MenuInput=inputs(["14","2","0"]));
            testCase.verifyEqual(replay.LastResult.Final.ManifestSHA256, done.Final.ManifestSHA256);
            clear cv fit plot

            % Publish later through option 12, then replay in a new MATLAB process.
            journal = fullfile(done.PipelineDirectory, "pipeline-manifest.json");
            journalSHA = finalInternal.checksum(journal, true);
            createHoldout(options.TestingPath);
            evaluated = run_demo("menu", args{:}, MenuInput=inputs(["12","2","1","0"]));
            general = evaluated.LastResult.Independent;
            testCase.assertEqual(general.Status, "complete");
            testCase.verifyEqual(string(general.Metadata.EvaluationMode), "general");
            testCase.verifyEqual(general.Metadata.SchemaVersion, 2);
            testCase.verifyFalse(general.OfficialEvaluation);
            testCase.verifyEqual(string(general.Metadata.EvaluationSourceSHA256), done.Manifest.SourceDigest);
            expectedTesting = general.OutputDirectory;
            blockedNames = ["run_cross_validation", "run_final_training", "fitPCA", "fitLDA", ...
                "selectPipelineConfig", "run_independent_testing", "benchmarkPipelineInference"];
            blocked = arrayfun(@(name) blockFunction(root, name), blockedNames, 'UniformOutput', false); %#ok<NASGU>
            blockedPaths = arrayfun(@(name) string(fileparts(which(name))), blockedNames);
            testCase.verifyFalse(isfolder(fullfile(done.FigureDirectory, "independent")));

            % A fresh MATLAB opens option 14 without a saved artifact selector.
            configPath = fullfile(root, "replay.mat");
            expected = done.Final.ManifestSHA256;
            save(configPath, 'options', 'expected', 'expectedTesting', 'blockedPaths');
            code = sprintf(['cd(''%s''); setup; s=load(''%s''); s.options.ShowFigures=usejava(''awt''); ' ...
                'a=namedargs2cell(s.options); ' ...
                'paths=cellstr(s.blockedPaths); addpath(paths{:},''-begin''); ' ...
                'd=run_demo("menu",a{:}, MenuInput=@replayInput); ' ...
                'assert(d.LastResult.Final.ManifestSHA256==s.expected); ' ...
                'assert(d.LastResult.Independent.OutputDirectory==s.expectedTesting); ' ...
                'assert(d.LastResult.PipelineTesting.Status=="Skipped"); ' ...
                'if usejava(''awt''), h=findall(groot,''Tag'',''gender-recognition-dashboard''); ' ...
                'assert(isscalar(h) && numel(findall(h,''Type'',''uitab''))==7); ' ...
                'tabs=findall(h,''Type'',''uitab''); group=tabs(1).Parent; ' ...
                'tab=tabs(string({tabs.Title})=="General evaluation"); assert(isscalar(tab)); ' ...
                'group.SelectedTab=tab; group.SelectionChangedFcn(group,struct(''NewValue'',tab)); ' ...
                'assert(isempty(findall(tab,''Tag'',''demo-render-error''))); close(h); end'], ...
                strrep(finalInternal.root(), '''', ''''''), strrep(configPath, '''', ''''''));
            % Pass the command through a script to avoid shell quoting of MATLAB expressions.
            runner = fullfile(root, "restart_check.m");
            writelines([string(code); "function value = replayInput(prompt)"; "persistent shown"; ...
                "if startsWith(prompt,'Choose pipeline'), value='1'; return; end"; ...
                "assert(strcmp(prompt,'Choice: '),'Unexpected menu prompt: %s',prompt)"; ...
                "if isempty(shown), shown=true; value='14'; else, value='0'; end"; "end"], runner);
            waitFlag = "";
            if ispc
                waitFlag = "-wait";
            end
            [status, log] = system(sprintf('"%s" %s -batch "run(''%s'')"', ...
                fullfile(matlabroot, 'bin', 'matlab'), waitFlag, strrep(runner, '''', '''''')));
            testCase.verifyEqual(status, 0, log);
            clear blocked
            testCase.verifyEqual(finalInternal.checksum(journal, true), journalSHA);
            testCase.verifyEqual(finalInternal.checksum(fullfile(done.Final.OutputDirectory, ...
                "model-manifest.json"), true), done.Final.ManifestSHA256);
            testCase.verifyFalse(isfolder(fullfile(done.FigureDirectory, "independent")));

            % A General attempt published inside the bundle must leave Stage 6 verifiable.
            nestedGeneral = run_independent_testing(done.Final.OutputDirectory, options.TestingPath, ...
                EvaluationMode="general", GeneratePlots=false);
            testCase.assertEqual(nestedGeneral.Status, "complete");
            pipeline = {'PipelineRun', done.PipelineDirectory};
            ambiguous = run_demo("complete", args{:}, pipeline{:});
            testCase.verifyEqual(ambiguous.Independent.Status, "selection required");
            chosen = run_demo("menu", args{:}, pipeline{:}, MenuInput=inputs(["14","2","0"]));
            testCase.verifyTrue(any(chosen.LastResult.Independent.OutputDirectory == ...
                [expectedTesting, nestedGeneral.OutputDirectory]));
            saved = run_demo("complete", args{:}, pipeline{:}, IndependentAttempt=nestedGeneral.OutputDirectory);
            testCase.verifyEqual(saved.PipelineTesting.Status, "Skipped");
            testCase.verifyEqual(saved.Final.ManifestSHA256, done.Final.ManifestSHA256);
            testCase.verifyEqual(finalInternal.checksum(journal, true), journalSHA);

            % Only the new fingerprint is eligible for automatic replay.
            image = fullfile(options.TestingPath, "man_1_1.png");
            changePixel(image);
            retrospective = run_independent_testing(done.Final.OutputDirectory, options.TestingPath, ...
                EvaluationMode="retrospective", GeneratePlots=false);
            replay = run_demo("complete", args{:}, pipeline{:});
            testCase.verifyEqual(replay.Independent.OutputDirectory, retrospective.OutputDirectory);
            testCase.verifyEqual(replay.Independent.Context, "Retrospective held-out validation");
            testCase.verifyFalse(replay.Independent.OfficialEvaluation);
            movefile(options.TestingPath, options.TestingPath + "-offline");
            offline = run_demo("complete", args{:}, pipeline{:}, IndependentAttempt=expectedTesting);
            testCase.verifyEqual(offline.Independent.OutputDirectory, expectedTesting);
            browsed = run_demo("menu", args{:}, pipeline{:}, MenuInput=inputs(["12","4","1","14","0"]));
            testCase.verifyEqual(browsed.LastResult.Independent.OutputDirectory, browsed.IndependentAttempt);
            testCase.verifyEqual(browsed.LastResult.Independent.Status, "complete");
            movefile(options.TestingPath + "-offline", options.TestingPath);

            % Removed and restored training-side artifacts govern manifest validity.
            figures = dir(fullfile(done.FigureDirectory, '**', '*.png'));
            file = fullfile(figures(1).folder, figures(1).name);
            backup = fullfile(root, 'backup.png');
            movefile(file, backup);
            testCase.verifyError(@() run_demo("complete", args{:}, PipelineRun=done.PipelineDirectory), ...
                'genderRecognition:PipelineSelection');
            movefile(backup, file);
            management = {'TrainingPath',options.TrainingPath,'TestingPath',options.TestingPath, ...
                'OutputDirectory',options.OutputDirectory,'Synthetic',true};
            preview = reset_results("preview", management{:});
            journals = preview.Runs([preview.Runs.Type] == "Full pipeline");
            testCase.verifyEqual(nnz([journals.State] == "Compatible"), 2);
            testCase.verifyTrue(any([journals.State] == "Incomplete"));
            archive = reset_results("archive", management{:}, Confirmation="ARCHIVE");
            testCase.assertTrue(archive.Changed);
            testCase.verifyFalse(isfolder(done.PipelineDirectory));
            testCase.verifyFalse(isfolder(done.FigureDirectory));
            testCase.verifyError(@() run_demo("complete", args{:}, PipelineRun=done.PipelineDirectory), ...
                'genderRecognition:PipelineSelection');
            [~, name] = fileparts(archive.Archive);
            restored = reset_results("restore", management{:}, Archive=name, Confirmation="RESTORE");
            testCase.assertTrue(restored.Changed);
            replay = run_demo("complete", args{:}, PipelineRun=done.PipelineDirectory);
            testCase.verifyEqual(replay.Final.ManifestSHA256, done.Final.ManifestSHA256);
            testCase.verifyTrue(isfolder(nestedGeneral.OutputDirectory));
            testCase.verifyEqual(replay.Independent.OutputDirectory, retrospective.OutputDirectory);
            testCase.verifyEqual(finalInternal.checksum(journal, true), journalSHA);
            % A restore or copy can give an older manifest a newer filesystem timestamp.
            older = java.io.File(char(fullfile(done.PipelineDirectory, 'pipeline-manifest.json')));
            testCase.assertTrue(older.setLastModified(java.lang.System.currentTimeMillis() + int64(60000)));
            replay = run_demo("complete", args{:});
            testCase.verifyEqual(replay.PipelineDirectory, reused.PipelineDirectory);

            % Rebuilding preserves every previously committed result.
            rebuilt = run_demo("full", args{:}, FullMode="rebuild");
            testCase.verifyNotEqual(rebuilt.PipelineDirectory, done.PipelineDirectory);
            testCase.verifyNotEqual(rebuilt.Manifest.Stages(6).Path, done.Manifest.Stages(6).Path);
            testCase.verifyTrue(isfolder(done.Manifest.Stages(6).Path));
            mismatched = run_demo("complete", args{:}, PipelineRun=rebuilt.PipelineDirectory, ...
                IndependentAttempt=retrospective.OutputDirectory);
            testCase.verifyEqual(mismatched.Independent.Status, "incompatible or invalid saved attempt");

            % Reuse the rebuilt pipeline's Official-mode evaluation and its frozen models.
            tested = run_demo("full", args{:});
            testCase.verifyEqual(tested.Manifest.Stages(6).Path, rebuilt.Manifest.Stages(6).Path);
            testCase.verifyEqual(tested.Manifest.Stages(7).Status, "Reused");
            testCase.verifyEqual(tested.Independent.Context, "Synthetic independent testing");
            testCase.verifyEqual(string(tested.Independent.Metadata.EvaluationMode), "official");
            officialReplay = run_demo("complete", args{:}, PipelineRun=tested.PipelineDirectory, ...
                IndependentAttempt=tested.Independent.OutputDirectory);
            testCase.verifyEqual(officialReplay.Independent.OutputDirectory, tested.Independent.OutputDirectory);
            testCase.verifyFalse(officialReplay.Independent.OfficialEvaluation);
            testCase.verifyEqual(tested.Independent.Status, "complete");
            testCase.verifyFalse(tested.Independent.OfficialEvaluation); % synthetic scope
            testCase.verifyEqual(tested.Manifest.Stages(6).Status, "Reused");
            official = run_independent_testing(tested.Final.OutputDirectory, options.TestingPath, GeneratePlots=false);
            blocker = blockFunction(root, "plotCrossValidationRun");
            testCase.verifyError(@() run_demo("full", args{:}, FinalRun=tested.Final.OutputDirectory, ...
                IndependentAttempt=official.OutputDirectory), 'pipelineTest:Injected');
            reusedTest = latestManifest(options.OutputDirectory);
            testCase.verifyEqual(string(reusedTest.Stages(7).Status), "Reused");
            testCase.verifyEqual(string(reusedTest.Stages(7).Path), official.OutputDirectory);
            clear blocker
            wrongMode = run_independent_testing(tested.Final.OutputDirectory, options.TestingPath, ...
                EvaluationMode="retrospective", GeneratePlots=false);
            testCase.assertEqual(wrongMode.Status, "complete");
            testCase.verifyError(@() run_demo("full", args{:}, IndependentAttempt=wrongMode.OutputDirectory), ...
                'genderRecognition:PipelineSelection');
            writelines("corrupted", fullfile(retrospective.OutputDirectory, "predictions.mat"));
            invalid = run_demo("complete", args{:}, pipeline{:}, IndependentAttempt=retrospective.OutputDirectory);
            testCase.verifyEqual(invalid.Independent.Status, "incompatible or invalid saved attempt");
            writelines("corrupted", fullfile(tested.Independent.OutputDirectory, "predictions.mat"));
            testCase.verifyError(@() run_demo("complete", args{:}, PipelineRun=tested.PipelineDirectory), ...
                'genderRecognition:PipelineSelection');

            % Changing a pixel in place makes all prior training fingerprints stale.
            files = dir(fullfile(options.TrainingPath, '*.png'));
            image = fullfile(files(1).folder, files(1).name);
            changePixel(image);
            testCase.verifyError(@() run_demo("complete", args{:}, PipelineRun=done.PipelineDirectory), ...
                'genderRecognition:PipelineSelection');
            blocker = blockFunction(root, "run_cross_validation"); %#ok<NASGU>
            testCase.verifyError(@() run_demo("full", args{:}), 'pipelineTest:Injected');
            changed = latestManifest(options.OutputDirectory);
            testCase.verifyEqual(string(changed.Stages(4).Status), "Failed");
        end

        function cancelAndCorruptManifest(testCase)
            folder = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            options = fixtureOptions(string(folder.Folder));
            args = namedargs2cell(options);
            run_demo("menu", args{:}, MenuInput=inputs(["16","3","3","0","0"]));
            testCase.verifyFalse(isfolder(options.OutputDirectory));
            broken = fullfile(options.OutputDirectory, "full-pipeline", "run-corrupt");
            mkdir(broken);
            writelines("{", fullfile(broken, "pipeline-manifest.json"));
            testCase.verifyError(@() run_demo("complete", args{:}, PipelineRun=broken), ...
                'genderRecognition:PipelineSelection');
            testCase.verifyError(@() run_demo("full", args{:}, FullMode="resume"), ...
                'genderRecognition:PipelineResume');
        end

        function cancelsActiveRunAndReturnsToMenu(testCase)
            folder = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            options = fixtureOptions(string(folder.Folder));
            args = namedargs2cell(options);
            lda = fullfile(options.OutputDirectory,"full-pipeline","run-*","features","diagnostics","lda-*","diagnostic.json");
            menu = run_demo("menu", args{:}, MenuInput=inputs(["16","3","1","0"]), ...
                CancelRequested=@() ~isempty(dir(lda)));
            testCase.verifyEmpty(fieldnames(menu.LastResult));
            m = latestManifest(options.OutputDirectory);
            testCase.verifyEqual(string(m.Status), "Cancelled");
            testCase.verifyEqual(string({m.Stages(3:5).Status}), ["Completed","Cancelled","Pending"]);
            testCase.verifyTrue(isfolder(m.Stages(3).Path));
            testCase.verifyTrue(isfile(fullfile(m.RunDirectory,'pipeline-summary.json')));
        end

        function keepsPipelineOutputOutsideDatasets(testCase)
            folder = testCase.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            options = fixtureOptions(string(folder.Folder));
            args = namedargs2cell(options);
            unsafe = fullfile(options.TrainingPath, "results");
            testCase.verifyError(@() run_demo("full", args{:}, OutputDirectory=unsafe), ...
                'genderRecognition:UnsafeResultsPath');
            testCase.verifyFalse(isfolder(unsafe));
            testCase.verifyError(@() run_demo("full", args{:}, TestingPath=fullfile(options.TrainingPath,"holdout")), ...
                'genderRecognition:DemoDatasetOverlap');
        end
    end
end

function createHoldout(path)
mkdir(path);
stream = RandStream('mt19937ar', 'Seed', 291);
for label = ["man","woman"]
    for n = 1:3
        imwrite(uint8(randi(stream, 255, [6 6])), fullfile(path, label + "_" + n + "_1.png"));
    end
end
end

function changePixel(path)
pixels = imread(path);
pixels(1) = bitxor(pixels(1), uint8(1));
imwrite(pixels, path);
end

function options = fixtureOptions(root)
training = fullfile(root, "training");
mkdir(training);
[~,~,~,config] = cvFixture(training);
config.Search.NumFolds = 4;
config.Search.RecommendFinal = true;
for key = ["pca_bayes","lda_bayes","pca_mlp","lda_mlp"]
    config.Search.Candidates.(key) = {};
end
options = struct('TrainingPath', training, 'TestingPath', fullfile(root,"holdout"), ...
    'OutputDirectory', fullfile(root,"output"), 'ShowFigures', false, 'Synthetic', true, ...
    'Verbosity', "summary", 'DiscoverDefaultRuns', false, 'SyntheticCVOverrides', config);
end

function cleanup = blockFunction(root, name)
path = string(tempname(root));
mkdir(path);
writelines(["function varargout = " + name + "(varargin)"; ...
    "error('pipelineTest:Injected','Injected stage failure.');"; "end"], fullfile(path, name + ".m"));
addpath(path, '-begin');
cleanup = onCleanup(@() rmpath(path));
end

function m = latestManifest(output)
files = dir(fullfile(output, "full-pipeline", "run-*", "pipeline-manifest.json"));
[~, idx] = max([files.datenum]);
m = jsondecode(fileread(fullfile(files(idx).folder,files(idx).name)));
end

function id = invalidDatasetError(path)
try
    finalInternal.loadImages(path);
    error('pipelineTest:UnexpectedSuccess','Invalid test inventory was accepted.');
catch cause
    id = cause.identifier;
end
end

function reader = inputs(choices)
k = 0;
reader = @read;
    function value = read(~)
        k = k + 1;
        assert(k <= numel(choices), 'Unexpected menu prompt.');
        value = choices(k);
    end
end
