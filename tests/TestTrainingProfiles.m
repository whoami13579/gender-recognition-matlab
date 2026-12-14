classdef TestTrainingProfiles < matlab.unittest.TestCase
    methods (Test)
        function profileCancellationIsTransactional(t)
            folder = t.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            root = string(folder.Folder);
            training = fullfile(root,"training");
            mkdir(training);
            cvFixture(training);
            args = {'TrainingPath',training,'TestingPath',fullfile(root,"absent"), ...
                'OutputDirectory',fullfile(root,"runs"),'DiscoverDefaultRuns',false, ...
                'ShowFigures',false,'Verbosity',"summary"};
            [text,menu] = captureProfileMenu(args,["17","16","0","16","2","0", ...
                "16","2","3","0","5","0","6","0","8","0","0"]);
            t.verifySubstring(text,"Enter a number from 0 to 16.");
            t.verifyEqual(menu.TrainingProfile,"official");
            t.verifyEmpty(fieldnames(menu.LastResult));
            t.verifyEqual([menu.BaselineRun,menu.NestedRun,menu.FinalRun],repmat("",1,3));
            t.verifyFalse(isfolder(fullfile(root,"runs")));
        end

        function officialMenuReuseAndProfileIsolation(t)
            folder = t.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            root = string(folder.Folder);
            training = fullfile(root,"training");
            mkdir(training);
            % Generated contract fixture, not evidence of real-world recognition accuracy.
            stream = RandStream('mt19937ar','Seed',124);
            labels = ["man","woman"];
            for label = 1:2
                for subject = 1:50
                    for view = 1:2
                        small = uint8(randi(stream,[10 170],8,8) + 40*(label-1));
                        pixels = repmat(kron(small,ones(80,'uint8')),1,1,3);
                        imwrite(pixels,fullfile(training,labels(label)+"_"+subject+"_"+view+".png"));
                    end
                end
            end
            args = {'TrainingPath',training,'TestingPath',fullfile(root,"absent"), ...
                'OutputDirectory',fullfile(root,"runs"),'DiscoverDefaultRuns',false, ...
                'ShowFigures',false,'Verbosity',"summary"};
            menu = run_demo("menu",args{:},MenuInput=profileInputs(["16","1","1","0"]));
            t.assertTrue(isfield(menu.LastResult,'Manifest'));
            original = menu.LastResult;
            t.verifyEqual(original.Manifest.TrainingProfile,"official");
            guards = profileBlock(root,["run_cross_validation","run_final_training"]);
            [text,menu] = captureProfileMenu(args,["16","1","1","16","2","1","0"]);
            t.verifySubstring(text,"Read-only replay attempted computation");
            t.verifyEqual(menu.TrainingProfile,"official");
            t.verifyEqual(menu.LastResult.Final.ManifestSHA256,original.Final.ManifestSHA256);
            t.verifyEqual([menu.LastResult.Manifest.Stages(4:6).Status],repmat("Reused",1,3));
            clear guards
        end

        function profileConflictsAndUnknownLegacy(t)
            t.verifyError(@() run_demo("full",TrainingProfile="general",Synthetic=true), ...
                'genderRecognition:DemoDataScope');
            t.verifyError(@() finalInternal.recordedProfile(struct('MatchesExpectedProfile',false)), ...
                'genderRecognition:DemoProvenanceUnavailable');
            t.verifyEqual(finalInternal.recordedProfile(struct('Synthetic',true)),"synthetic");
        end

        function validatesActualGroupsAndDuplicates(t)
            folder = t.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            path = string(folder.Folder);
            cfg = crossValidationConfig(struct('TrainingProfile',"general"));
            t.verifyError(@() finalInternal.loadImages(path),'genderRecognition:EmptyDataset');
            for k = 1:6
                imwrite(uint8(k*ones(8,8)),fullfile(path,"man_"+k+"_1.png"));
                [~,index,report] = finalInternal.loadImages(path);
                t.verifyError(@() finalInternal.validateTraining(report,index,cfg), ...
                    'genderRecognition:UnexpectedDatasetProfile');
            end
            for k = 1:4
                imwrite(uint8((k+10)*ones(9,8)),fullfile(path,"woman_"+k+"_1.png"));
            end
            [~,index,report] = finalInternal.loadImages(path);
            t.verifyError(@() finalInternal.validateTraining(report,index,cfg), ...
                'genderRecognition:InsufficientClassGroups');
            imwrite(uint8(ones(8,8)),fullfile(path,"woman_5_1.png"));
            [~,index,report] = finalInternal.loadImages(path);
            t.verifyError(@() finalInternal.validateTraining(report,index,cfg), ...
                'genderRecognition:ConflictingLabels');
            imwrite(uint8(11*ones(9,8)),fullfile(path,"woman_5_1.png"));
            [~,index,report] = finalInternal.loadImages(path);
            t.verifyError(@() finalInternal.validateTraining(report,index,cfg), ...
                'genderRecognition:DuplicateLeakage');
        end

        function scaleAndInnerLeakage(t)
            cfg = crossValidationConfig(struct('TrainingProfile',"general"));
            for n = [50 100 200 500 1000]
                y = double((1:n).' > floor(n*0.6));
                index = struct('Labels',y,'Subjects',"person"+(1:n).','Hashes',"hash"+(1:n).');
                report = struct('NumImages',n,'ClassCounts',[nnz(~y) nnz(y)],'ConflictingLabelPairs',0);
                [~,outer,final] = finalInternal.validateTraining(report,index,cfg);
                t.verifyEqual(unique(outer),(1:5).');
                t.verifyEqual(unique(final),(1:4).');
            end
            % Two subjects can share an outer fold but separate in an inner fit.
            rows = find(outer ~= 1);
            [~,inner] = createFolds(y(rows),index.Subjects(rows),struct('NumFolds',4));
            group = find(outer(rows) == 2 & y(rows) == 0);
            pair = group(find(inner.SampleToFold(group) ~= inner.SampleToFold(group(1)),1));
            t.assertNotEmpty(pair);
            index.Hashes(rows(pair)) = index.Hashes(rows(group(1)));
            t.verifyError(@() finalInternal.validateTraining(report,index,cfg), ...
                'genderRecognition:DuplicateLeakage');
        end

        function generalHandoffAndTestIsolation(t)
            folder = t.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            root = string(folder.Folder);
            path = fullfile(root,"training");
            mkdir(path);
            cvFixture(path);
            imwrite(uint8(reshape(1:90,9,10)),fullfile(path,"man_1_3.png"));
            t.verifyError(@() run_final_training(path),'genderRecognition:UnexpectedDatasetProfile');
            t.verifyError(@() run_final_training(path,TrainingProfile="general"), ...
                'genderRecognition:InvalidRecommendation');
            cfg = struct('TrainingProfile',"general",'OutputDirectory',fullfile(root,"cv"), ...
                'GeneratePlots',false,'Benchmark',struct('NumRepeats',1,'WarmupRuns',0), ...
                'Pipeline',struct('MLP',struct('MaxEpochs',2)));
            for key = ["lda_mlp","lda_bayes"]
                cfg.Search.Candidates.(key) = {};
            end
            invalid = cfg;
            invalid.Pipeline.PCA.NumComponents = 40;
            t.verifyError(@() run_cross_validation(path,invalid),'genderRecognition:InfeasibleTraining');
            base = run_cross_validation(path,cfg);
            t.verifyEqual(base.Metadata.Dataset.ClassCounts,[13 12]);
            t.verifyFalse(base.Metadata.Dataset.Synthetic);
            t.verifyFalse(base.Metadata.Dataset.MatchesExpectedProfile);
            t.verifyLessThan(max([base.Records.NumFeatures]),40);
            cfg.Mode = "nested";
            nested = run_cross_validation(path,cfg);
            args = {'TrainingProfile',"general",'OutputDirectory',fullfile(root,"models"), ...
                'BaselineRun',base.OutputDirectory,'NestedRun',nested.OutputDirectory,'Benchmark',cfg.Benchmark};
            final = run_final_training(path,args{:});
            models = loadFinalModels(final.OutputDirectory);
            t.verifyEqual([models.NumTrainingSamples],repmat(25,1,4));
            test = fullfile(root,"holdout");
            mkdir(test);
            imwrite(uint8(reshape(101:200,10,10)),fullfile(test,"woman_55_1.png"));
            for mode = ["general","retrospective"]
                attempt = run_independent_testing(final.OutputDirectory,test,EvaluationMode=mode,GeneratePlots=false);
                [records,meta,data] = loadIndependentTestRun(attempt.OutputDirectory);
                t.verifyEqual(numel(records),4);
                t.verifyEqual(string(meta.TrainingProfile),"general");
                t.verifyFalse(data.Integrity.OfficialEligible);
                t.verifyFalse(meta.OfficialEvaluation);
            end
            imwrite(uint8(reshape(2:91,9,10)),fullfile(path,"man_1_3.png"));
            t.verifyError(@() run_final_training(path,args{:}),'genderRecognition:TrainingFingerprintMismatch');
        end

        function generalHeadlessReuse(t)
            folder = t.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            root = string(folder.Folder);
            path = fullfile(root,"training");
            mkdir(path);
            cvFixture(path);
            args = {'TrainingPath',path,'TrainingProfile',"general",'TestingPath',fullfile(root,"absent"), ...
                'ShowFigures',false,'DiscoverDefaultRuns',false,'OutputDirectory',fullfile(root,"runs")};
            holdout = fullfile(root,"absent");
            mkdir(holdout);
            imwrite(uint8(reshape(1:100,10,10)),fullfile(holdout,"woman_99_1.png"));
            t.verifyError(@() run_demo("full",args{:}),'genderRecognition:UnexpectedDatasetProfile');
            movefile(holdout,fullfile(root,"offline"));
            menu = run_demo("menu",args{:},MenuInput=profileInputs(["16","2","2","0"]));
            run = menu.LastResult;
            t.verifyEqual(menu.TrainingProfile,"general");
            t.verifyEqual(run.Manifest.Stages(6).Status,"Reused");
            t.verifyEqual(run.Manifest.Status,"Completed");
            t.verifyEqual(run.Manifest.Stages(7).Status,"Skipped");
            % A new default (Official) session must find the General experiment without fitting.
            fresh = args;
            fresh(3:4) = []; % Deliberately omit TrainingProfile.
            checksums = profileSnapshot(fullfile(root,"runs"));
            guards = profileBlock(root,["run_cross_validation","run_final_training", ...
                "selectPipelineConfig","run_independent_testing"]);
            direct = run_demo("menu",fresh{:},MenuInput=profileInputs(["14","15","1","0","0"]));
            t.verifyEqual(direct.LastResult.Final.TrainingProfile,"general");
            t.verifyEqual(direct.TrainingProfile,"general");
            t.verifyEqual(direct.LastResult.PipelineDirectory,run.PipelineDirectory);
            t.verifyEqual(profileSnapshot(fullfile(root,"runs")),checksums);
            headless = run_demo("complete",fresh{:});
            t.verifyEqual(headless.Final.ManifestSHA256,run.Final.ManifestSHA256);
            % Separate MATLAB process, default profile, no pinned artifacts or fitting allowed.
            profileRestart(t,root,fresh,run.Final.ManifestSHA256);
            t.verifyEqual(profileSnapshot(fullfile(root,"runs")),checksums);
            imagePath = fullfile(path,"man_1_1.png");
            originalPixels = imread(imagePath);
            changedPixels = originalPixels;
            changedPixels(1) = bitxor(changedPixels(1),uint8(1));
            imwrite(changedPixels,imagePath);
            t.verifyError(@() run_demo("complete",fresh{:},PipelineRun=run.PipelineDirectory), ...
                'genderRecognition:PipelineSelection');
            imwrite(originalPixels,imagePath);
            t.verifyEqual(profileSnapshot(fullfile(root,"runs")),checksums);
            clear guards
            % General reuse, cancellation, and a failed Official switch preserve session selection.
            menu = run_demo("menu",args{:},MenuInput=profileInputs(["16","2","1", ...
                "16","0","16","1","0","16","1","1","0"]));
            t.verifyEqual(menu.TrainingProfile,"general");
            t.verifyEqual(menu.LastResult.Final.ManifestSHA256,run.Final.ManifestSHA256);
            t.verifyNotEqual(menu.LastResult.Manifest.TrainingProfile,"official");
            replay = run_demo("full",args{:},FullMode="reuse");
            t.verifyEqual([replay.Manifest.Stages(4:6).Status],repmat("Reused",1,3));
            % Multiple compatible completed experiments require an explicit choice in Option 14.
            checksums = profileSnapshot(fullfile(root,"runs"));
            [text, selected] = captureProfileMenu(fresh,["14","2","0"]);
            t.verifySubstring(text,"Compatible completed pipelines");
            t.verifySubstring(text,"general |");
            t.verifyEqual(selected.LastResult.Final.TrainingProfile,"general");
            t.verifyEqual(profileSnapshot(fullfile(root,"runs")),checksums);
            cancelled = run_demo("menu",args{:},MenuInput=profileInputs(["14","0","0"]));
            t.verifyEmpty(fieldnames(cancelled.LastResult));
            t.verifyEqual(cancelled.TrainingProfile,"general");
            % Option 12 discovers General frozen models in a default session.
            evaluated = run_demo("menu",fresh{:},TestingPath=fullfile(root,"offline"), ...
                MenuInput=profileInputs(["12","2","1","0"]));
            t.verifyEqual(evaluated.TrainingProfile,"general");
            t.verifyEqual(evaluated.LastResult.Independent.Status,"complete");
            t.verifyFalse(evaluated.LastResult.Independent.OfficialEvaluation);
            t.verifyEqual(evaluated.LastResult.Final.ManifestSHA256,run.Final.ManifestSHA256);
            % Rebuild preserves previous results and keeps the selected General profile.
            rebuilt = run_demo("menu",fresh{:},MenuInput=profileInputs(["16","2","3","1","0"]));
            t.verifyNotEqual(rebuilt.LastResult.Final.ManifestSHA256,run.Final.ManifestSHA256);
            t.verifyEqual(rebuilt.LastResult.Manifest.TrainingProfile,"general");
            t.verifyTrue(isfolder(run.Final.OutputDirectory));
            before = dir(fullfile(root,"runs","**","model-manifest.json"));
            run_demo("complete",args{:},PipelineRun=run.PipelineDirectory);
            t.verifyEqual(dir(fullfile(root,"runs","**","model-manifest.json")),before);
            management = args(1:6);
            output = fullfile(root,"runs");
            preview = reset_results("preview",management{:},OutputDirectory=output);
            t.verifyTrue(any([preview.Runs.Type] == "Final models" & [preview.Runs.State] == "Compatible"));
            archive = reset_results("archive",management{:},OutputDirectory=output,Confirmation="ARCHIVE");
            t.assertTrue(archive.Changed);
            [~,name] = fileparts(archive.Archive);
            restored = reset_results("restore",management{:},OutputDirectory=output,Archive=name,Confirmation="RESTORE");
            t.assertTrue(restored.Changed);
            recovered = run_demo("complete",args{:},PipelineRun=run.PipelineDirectory);
            t.verifyEqual(recovered.Final.ManifestSHA256,run.Final.ManifestSHA256);
        end
    end
end

function reader = profileInputs(choices)
k = 0;
reader = @read;
    function value = read(~)
        k = k + 1;
        assert(k <= numel(choices), 'profileTest:UnexpectedPrompt', 'Unexpected menu prompt.');
        value = choices(k);
    end
end

function [text, result] = captureProfileMenu(args, choices)
text = evalc('result = run_demo("menu",args{:},MenuInput=profileInputs(choices));');
end

function rows = profileSnapshot(root)
files = dir(fullfile(root,"**","*"));
files = files(~[files.isdir]);
rows = strings(numel(files),3);
for k = 1:numel(files)
    path = string(fullfile(files(k).folder,files(k).name));
    rows(k,:) = [path,finalInternal.checksum(path,true),compose('%.17g',files(k).datenum)];
end
rows = sortrows(rows);
end

function cleanup = profileBlock(root,names)
path = string(tempname(root));
mkdir(path);
for name = names
    writelines(["function varargout = " + name + "(varargin)"; ...
        "error('profileTest:Computation','Read-only replay attempted computation.');"; "end"], ...
        fullfile(path,name+".m"));
end
addpath(path,'-begin');
cleanup = onCleanup(@() rmpath(path));
end

function profileRestart(t,root,args,expected)
blockedPaths = unique(string(fileparts(which('run_cross_validation'))));
config = fullfile(root,'restart-profile.mat');
save(config,'args','expected','blockedPaths');
runner = fullfile(root,'restart_profile.m');
code = sprintf(['cd(''%s''); setup; s=load(''%s''); addpath(s.blockedPaths,''-begin''); ' ...
    'd=run_demo("menu",s.args{:},MenuInput=@replayInput); ' ...
    'assert(d.LastResult.Final.ManifestSHA256==s.expected); ' ...
    'assert(d.LastResult.Final.TrainingProfile=="general");'], ...
    strrep(finalInternal.root(),'''',''''''),strrep(config,'''',''''''));
writelines([string(code); "function v=replayInput(prompt)"; "persistent shown"; ...
    "assert(strcmp(prompt,'Choice: '),'Unexpected prompt: %s',prompt);"; ...
    "if isempty(shown), shown=true; v='14'; else, v='0'; end"; "end"],runner);
flag = "";
if ispc
    flag = "-wait";
end
[status,log] = system(sprintf('"%s" %s -batch "run(''%s'')"', ...
    fullfile(matlabroot,'bin','matlab'),flag,strrep(runner,'''','''''')));
t.verifyEqual(status,0,log);
end
