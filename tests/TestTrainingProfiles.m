classdef TestTrainingProfiles < matlab.unittest.TestCase
    methods (Test)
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
            run = run_demo("full",args{:},FullMode="resume");
            t.verifyEqual(run.Manifest.Stages(6).Status,"Reused");
            t.verifyEqual(run.Manifest.Status,"Completed");
            t.verifyEqual(run.Manifest.Stages(7).Status,"Skipped");
            replay = run_demo("full",args{:},FullMode="reuse");
            t.verifyEqual([replay.Manifest.Stages(4:6).Status],repmat("Reused",1,3));
            before = dir(fullfile(root,"runs","**","model-manifest.json"));
            run_demo("complete",args{:});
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
