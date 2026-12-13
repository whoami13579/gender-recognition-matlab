function result = demoMenu(options, execute, action, discoverProfiles)
% Keep explicit selectors pinned and commit successful menu selections in memory.
interactive = nargin < 3;
if nargin < 4
    discoverProfiles = interactive;
end
configuredTraining = options.TrainingPath;
configuredTesting = options.TestingPath;
configuredOutput = options.OutputDirectory;
options.OutputDirectory = finalInternal.resolvePath(options.OutputDirectory);
selectors = ["BaselineRun", "NestedRun", "FinalRun", "IndependentAttempt"];
names = ["baseline cross-validation", "nested cross-validation", "final models", "independent testing"];
pinned = strings(1, 4);
for selectorIndex = 1:4
    selectorPath = options.(selectors(selectorIndex));
    if strlength(selectorPath) > 0
        pinned(selectorIndex) = finalInternal.resolvePath(selectorPath);
    end
end
selected = pinned;
offlineAttempt = "";
cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
catalog = cell(1, 3);
training = struct();
testing = "";
result = struct();
last = struct();
datasetError = [];

if ~interactive
    refresh();
    result = dispatch(14);
    return
end

while true
    refresh();
    showStatus();
    showMenu(options.TrainingProfile);
    menuChoice = readChoice('Choice: ', 16);
    if menuChoice == 0
        for selectorIndex = 1:4
            result.(selectors(selectorIndex)) = selected(selectorIndex);
        end
        result.LastResult = last;
        result.TrainingProfile = options.TrainingProfile;
        return
    end
    previous = selected;
    previousOffline = offlineAttempt;
    previousOptions = options;
    try
        operationResult = dispatch(menuChoice);
        if ~isempty(fieldnames(operationResult))
            last = operationResult;
        end
    catch cause
        selected = previous;
        offlineAttempt = previousOffline;
        options = previousOptions;
        refresh();
        if strcmp(cause.identifier, 'genderRecognition:DemoCancelled')
            fprintf('Cancelled. Returning to the main menu.\n');
        else
            fprintf(2, '%s [%s]\nReturning to the main menu.\n', cause.message, cause.identifier);
            if options.Verbosity == "debug"
                fprintf(2, '%s\n', getReport(cause, 'extended', 'hyperlinks', 'off'));
            end
        end
    end
end

    function refresh()
        try
            [options.TrainingPath, options.TestingPath] = ...
                finalInternal.resolveTrainingPath(configuredTraining, configuredTesting);
            datasetError = [];
        catch cause
            if ~interactive
                rethrow(cause);
            end
            datasetError = cause;
            return
        end
        [catalog, training, testing] = demoCatalog(options, pinned, cache);
        for k = 1:3
            if pinned(k) == "" && selected(k) ~= "" && ...
                    ~any(string([catalog{k}.Path]) == selected(k) & string([catalog{k}.State]) == "Verified")
                selected(k) = "";
            end
        end
        if selected(3) == "" && pinned(4) == ""
            selected(4) = "";
        end
        if options.Verbosity == "debug"
            for stage = 1:3
                for entry = catalog{stage}
                    fprintf('%s | %s | %s\n', entry.State, entry.Path, entry.Detail);
                end
            end
            if ~isempty(training.Value)
                fprintf('Decoded training SHA-256: %s\n', training.Value.Digest);
            elseif training.State ~= "Missing"
                fprintf('Training verification: %s\n', training.Detail);
            end
        end
    end

    function showStatus()
        fprintf('\n-------------------- Project Status ------------------------\n');
        if ~isempty(datasetError)
            fprintf('Dataset configuration      : Invalid\n%s [%s]\n', ...
                datasetError.message, datasetError.identifier);
            fprintf('------------------------------------------------------------\n');
            return
        end
        modelChoices = sets(3, selected);
        count = numel(pipelineMethods());
        finalStatus = stageStatus(3, modelChoices, "Ready (" + count + "/" + count + ")");
        independentStatus = "Pending";
        if size(modelChoices, 1) == 1
            [attempts, rejected] = availableAttempts(catalog{3}(modelChoices(1, 3)));
            attempts = preferSelectedAttempt(attempts);
            if numel(attempts) > 1
                independentStatus = "Selection Required";
            elseif isscalar(attempts)
                independentStatus = capitalize(string(attempts.Value.Status));
                if string(attempts.Value.Status) == "complete"
                    independentStatus = "Completed";
                end
            elseif rejected ~= ""
                independentStatus = rejected;
            end
        elseif size(modelChoices, 1) > 1
            independentStatus = "Not Verified (select final models)";
        end
        readiness = "Not Ready";
        allChoices = sets(1:3, selected);
        if size(allChoices, 1) > 1
            readiness = "Selection Required";
        elseif size(allChoices, 1) == 1
            readiness = "Ready";
        end
        trainingStatus = training.State;
        if training.State == "Verified"
            trainingStatus = training.Detail;
        end
        statuses = [trainingStatus, stageStatus(1, sets(1, selected), "Completed"), ...
            stageStatus(2, sets(2, selected), "Completed"), finalStatus, testing, ...
            independentStatus, readiness];
        labels = ["Training Dataset", "Baseline Cross-Validation", "Nested Cross-Validation", ...
            "Final Models", "Independent Test Dataset", "Independent Testing", "Complete Demonstration"];
        for k = 1:numel(labels)
            fprintf('%-27s: %s\n', labels(k), statuses(k));
        end
        fprintf('------------------------------------------------------------\n');
    end

    function label = stageStatus(stage, choices, ready)
        label = "Pending";
        if size(choices, 1) > 1
            label = "Selection Required";
        elseif size(choices, 1) == 1
            label = ready;
        elseif ~isempty(catalog{stage})
            states = string([catalog{stage}.State]);
            if any(states == "Verified")
                label = "Incompatible";
            else
                label = strjoin(unique(states, 'stable'), " / ");
            end
        elseif stage == 3
            label = "Missing";
        end
    end

    function output = dispatch(choice)
        if choice == 15
            output = manageResults();
            return
        end
        if interactive
            % A configured directory link can change while the menu waits for input.
            [trainingPath, testingPath] = finalInternal.resolveTrainingPath(configuredTraining, configuredTesting);
            if ~isempty(datasetError) || trainingPath ~= options.TrainingPath || testingPath ~= options.TestingPath
                refresh();
            end
        end
        if ~isempty(datasetError)
            rethrow(datasetError);
        end
        output = struct();
        if interactive && any(choice == [5,6,8]) && training.State ~= "Verified"
            fprintf('Current training profile could not validate this dataset. Select a session profile.\n');
            adoptProfile(chooseProfile());
        end
        if any(choice == [12,14]) && discoverProfiles
            discoverSavedProfiles(choice);
        elseif choice == 14 && ~options.Synthetic
            requireTraining();
        end
        switch choice
            case {1, 2, 3, 4}
                requireDirectory();
                output = demoDiagnostics(choice, options);
            case {5, 6}
                output = runCV(choice - 4);
            case 7
                output = inspectCV();
            case 8
                output = train();
            case {9, 10, 11, 12}
                if choice == 11 && isempty(sets(3, selected)) && pinned(3) == ""
                    status = struct('Context', "Independent testing", 'Status', "unavailable", ...
                        'Records', struct([]), 'OutputDirectory', "");
                    showIndependentStatus(status, "Unavailable", false);
                    output.Independent = status;
                    return
                end
                rows = chooseSet(3, sets(3, selected), ...
                    choice == 12 && training.State == "Missing" && pinned(3) == "");
                model = catalog{3}(rows(3));
                adoptProfile(finalInternal.recordedProfile(model.Value.Info));
                output.Final = model.Value.Info;
                switch choice
                    case 9
                        showDemoModels(output.Final, model.Value.Pipelines, true, options.Verbosity);
                        if options.ShowFigures
                            showDemoPages("Verified final models", ...
                                demoPresentation.modelPages(output.Final, model.Value.Pipelines), options);
                        end
                    case 10
                        current = imageOptions();
                        if current.ImagePath == ""
                            cancel();
                        end
                        showDemoModels(output.Final, model.Value.Pipelines, false, options.Verbosity);
                        output.Prediction = demoImage(model.Value.Pipelines, current);
                    otherwise
                        output.Independent = independent(model, choice == 12, false);
                        if choice == 11 || output.Independent.Status ~= "complete"
                            showIndependentStatus(output.Independent, numel(model.Value.Pipelines) + "/" + ...
                                numel(pipelineMethods()) + " verified", true);
                        elseif options.ShowFigures
                            demoPresentation.showTestingDashboard(output.Independent.OutputDirectory, options.OutputDirectory);
                        end
                end
                select(3, model.Path);
            case 13
                output = figures();
            case 16
                profile = chooseProfile();
                fprintf(['Full Experiment Pipeline\n1. Reuse compatible results (default)\n' ...
                    '2. Resume incomplete pipeline\n3. Full rebuild from scratch\n0. Return to main menu\n']);
                modes = ["reuse","resume","rebuild"];
                mode = readChoice('Pipeline mode [1]: ', 3, 1);
                if mode == 0
                    cancel();
                end
                current = options;
                current.TrainingProfile = profile;
                current.Synthetic = profile == "synthetic";
                current.FullMode = modes(mode);
                if mode == 3
                    fprintf('Recompute every stage in new output directories and keep previous results.\n');
                    if readChoice('1. Confirm full rebuild   0. Cancel: ', 1) == 0
                        cancel();
                    end
                end
                adoptProfile(profile);
                output = demoFullPipeline(current, execute);
                selected = string({output.Manifest.Stages(4:7).Path});
                offlineAttempt = "";
            case 14
                [found, saved] = selectPipeline();
                if found
                    output = saved;
                    return
                end
                rows = chooseSet(1:3, sets(1:3, selected));
                baseline = catalog{1}(rows(1));
                nested = catalog{2}(rows(2));
                model = catalog{3}(rows(3));
                adoptProfile(finalInternal.recordedProfile(model.Value.Info));
                environment = struct('Training', training.State, 'Testing', testing);
                output = demoComplete(baseline.Value, nested.Value, model.Value, options, ...
                    @presentationImage, @() independent(model, false, true), interactive, environment);
                select(1, baseline.Path);
                select(2, nested.Path);
                select(3, model.Path);
        end
    end

    function profile = chooseProfile()
        fprintf(['Select Training Profile\n1. Official training\n2. General training\n' ...
            '3. Synthetic training\n0. Return to main menu\n']);
        idx = readChoice('Training profile: ', 3);
        if idx == 0
            cancel();
        end
        profiles = ["official","general","synthetic"];
        profile = profiles(idx);
        assert(profile == "synthetic" || isempty(fieldnames(options.SyntheticCVOverrides)), ...
            'genderRecognition:DemoDataScope', 'Fixture overrides require Synthetic training.');
    end

    function adoptProfile(profile)
        fprintf('Recorded training profile: %s\n', profile);
        if options.TrainingProfile ~= profile
            options.TrainingProfile = profile;
            options.Synthetic = profile == "synthetic";
            selected = pinned;
            offlineAttempt = "";
            refresh();
        end
    end

    function profiles = applicableProfiles()
        profiles = options.TrainingProfile;
        if discoverProfiles && ~options.Synthetic
            profiles = ["official","general"];
        end
    end

    function discoverSavedProfiles(choice)
        merged = cell(1,3);
        for profile = applicableProfiles()
            current = options;
            current.TrainingProfile = profile;
            current.Synthetic = profile == "synthetic";
            [entries, identity, ~] = demoCatalog(current, pinned, cache);
            offlineFixture = profile == "synthetic" && identity.State == "Missing" && ...
                all(pinned(1:3) ~= "");
            if choice == 12 && identity.State == "Missing" && profile ~= "synthetic"
                % readBundle verified the frozen state and stored training index.
                % Only independent testing may use these without current images;
                % keep rejected entries so requireSet can explain validation failures.
                merged{3} = [merged{3}, entries{3}];
                continue
            end
            if identity.State ~= "Verified" && ~offlineFixture
                continue
            end
            for stage = 1:3
                verified = entries{stage}(string([entries{stage}.State]) == "Verified");
                merged{stage} = [merged{stage}, verified];
            end
        end
        catalog = merged;
        % Preserve explicit CV/fold choices for presentation. Option 12 can browse other models.
        if choice == 12
            selected(3:4) = pinned(3:4);
        end
    end

    function output = manageResults()
        output = struct();
        root = configuredOutput;
        if options.DiscoverDefaultRuns && samePath(options.OutputDirectory, finalInternal.resolvePath("results/demo"))
            root = "results";
        end
        actions = ["preview", "clean-incompatible", "archive", "delete", "restore"];
        while true
            fprintf('%s\n', "", "Experiment Result Management", ...
                "1. Preview saved results", "2. Archive incompatible results", ...
                "3. Archive and reset all results", "4. Permanently delete all results", ...
                "5. Restore archived results", "0. Return to main menu");
            choice = readChoice('Choice: ', numel(actions));
            if choice == 0
                return
            end
            try
                report = reset_results(actions(choice), TrainingPath=configuredTraining, ...
                    TestingPath=configuredTesting, OutputDirectory=root, TrainingProfile=options.TrainingProfile, ...
                    Interactive=true, MenuInput=options.MenuInput, Verbosity=options.Verbosity);
                if report.Changed
                    invalidateResults();
                end
            catch cause
                if choice ~= 1
                    invalidateResults();
                end
                fprintf(2, '%s [%s]\n', cause.message, cause.identifier);
                if options.Verbosity == "debug"
                    fprintf(2, '%s\n', getReport(cause, 'extended', 'hyperlinks', 'off'));
                end
            end
        end
    end

    function invalidateResults()
        cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
        pinned(pinned ~= "" & ~isfolder(pinned)) = "";
        selected(selected ~= "" & ~isfolder(selected)) = "";
        offlineAttempt = "";
        last = struct();
    end

    function [found, demo] = selectPipeline()
        found = false;
        demo = struct();
        history = pipelineHistory(options.OutputDirectory);
        explicit = options.PipelineRun ~= "";
        if explicit
            path = finalInternal.resolvePath(options.PipelineRun);
            history = history(cellfun(@(m) strcmp(m.RunDirectory, path), history));
        end
        candidates = {};
        if ~isempty(history)
            source = pipelineSource();
            for i = 1:numel(history)
                m = history{i};
                if ~strcmp(m.Status, 'Completed') || ~strcmp(m.TrainingPath, options.TrainingPath)
                    continue
                end
                paths = string({m.Stages(4:6).Path});
                if any(selected(1:3) ~= "" & selected(1:3) ~= paths)
                    continue
                end
                try
                    profile = finalInternal.recordedProfile(m.Dataset);
                    if ~ismember(profile, applicableProfiles())
                        continue
                    end
                    current = options;
                    current.TrainingProfile = profile;
                    current.Synthetic = profile == "synthetic";
                    [~, identity, ~] = demoCatalog(current, pinned, cache);
                    if identity.State ~= "Verified" || ~strcmp(m.Key, pipelineKey(current, identity.Value, source))
                        continue
                    end
                    assignment = verifyPipelineArtifacts(m);
                    baseline = pipelineCheckCV("baseline", paths(1), current, identity.Value, assignment);
                    nested = pipelineCheckCV("nested", paths(2), current, identity.Value, assignment);
                    pipelineCheckFinal(paths(3), current, baseline, nested, identity.Value);
                    candidates{end+1} = struct('Run', m, 'Assignment', assignment, ...
                        'Training', identity.Value); %#ok<AGROW>
                catch cause
                    fprintf(2, 'Skipping pipeline %s (%s).\n', m.RunDirectory, cause.message);
                end
            end
        end
        if isempty(candidates)
            assert(~explicit, 'genderRecognition:PipelineSelection', 'The requested pipeline is unavailable or incompatible.');
            return
        end
        idx = 1;
        if numel(candidates) > 1
            fprintf('Compatible completed pipelines (newest first):\n');
            for k = 1:numel(candidates)
                run = candidates{k}.Run;
                fprintf('%d. %s | %s | %s\n', k, finalInternal.recordedProfile(run.Dataset), ...
                    run.Stages(9).EndedUTC, run.RunDirectory);
            end
            if interactive
                idx = readChoice('Choose pipeline [1], or 0 to cancel: ', numel(candidates), 1);
                if idx == 0
                    cancel();
                end
            end
        end
        m = candidates{idx}.Run;
        adoptProfile(finalInternal.recordedProfile(m.Dataset));
        demo = pipelinePresent(m, options, candidates{idx}.Training, candidates{idx}.Assignment, ...
            @(model, recorded) independent(model, false, true, recorded));
        selected = [string({m.Stages(4:6).Path}), demo.Independent.OutputDirectory];
        found = true;
    end

    function output = runCV(stage)
        requireTraining();
        modes = ["baseline", "nested"];
        tasks = ["Fit and benchmark four methods on five outer folds.", ...
            "Run five outer folds, inner hyperparameter search and full-training configuration selection."];
        choices = sets(stage, pinned);
        if pinned(stage) ~= "" && isempty(choices)
            requireSet(stage, choices);
        end
        reuse = confirm(tasks(stage), ~isempty(choices), pinned(stage) == "");
        if reuse
            row = chooseSet(stage, choices);
            entry = catalog{stage}(row(stage));
            output.(capitalize(modes(stage))) = entry.Value;
        else
            output = execute(modes(stage), options);
            run = output.(capitalize(modes(stage)));
            entry = checkNewRun(stage, run);
        end
        showDemoCV(entry.Value, modes(stage), options.FoldDetails || options.Verbosity ~= "summary", options.Verbosity);
        if options.ShowFigures || (stage == 2 && options.Verbosity ~= "summary")
            pages = cvPages(entry.Value, modes(stage));
            showDemoPages(entry.Value.Context, pages, options);
        end
        select(stage, entry.Path);
    end

    function output = inspectCV()
        fprintf('1. Baseline CV\n2. Nested CV\n3. Both compatible CV runs\n0. Cancel\n');
        choice = readChoice('Which results? ', 3);
        if choice == 0
            cancel();
        end
        stages = choice;
        if choice == 3
            stages = 1:2;
        end
        rows = chooseSet(stages, sets(stages, pinned));
        output = struct();
        for k = stages
            modes = ["baseline", "nested"];
            entry = catalog{k}(rows(k));
            showDemoCV(entry.Value, modes(k), options.Verbosity ~= "summary" || options.FoldDetails, options.Verbosity);
            output.(capitalize(modes(k))) = entry.Value;
            select(k, entry.Path);
        end
        if options.ShowFigures
            if choice == 3
                pages = demoPresentation.comparisonPages(output.Baseline, output.Nested);
                baselineComplexity = demoPresentation.cvComplexityPage(output.Baseline);
                baselineComplexity.Name = "Baseline CV Model Complexity";
                nestedComplexity = demoPresentation.cvComplexityPage(output.Nested);
                nestedComplexity.Name = "Nested CV Model Complexity";
                pages = [pages, baselineComplexity, nestedComplexity];
            else
                pages = cvPages(output.(capitalize(modes(choice))), modes(choice));
            end
            showDemoPages("Inspect cross-validation", pages, options);
        end
    end

    function output = train()
        requireTraining();
        rows = chooseSet(1:2, sets(1:2, selected));
        current = options;
        current.BaselineRun = catalog{1}(rows(1)).Path;
        current.NestedRun = catalog{2}(rows(2)).Path;
        selection = [current.BaselineRun, current.NestedRun, pinned(3:4)];
        candidates = sets(1:3, selection);
        if pinned(3) ~= "" && isempty(candidates)
            requireSet(3, candidates);
        end
        reuse = confirm("Freeze the selected settings and fit and verify all four full-training models.", ...
            ~isempty(candidates), pinned(3) == "");
        if reuse
            rows = chooseSet(3, candidates);
            entry = catalog{3}(rows(3));
            output.Final = entry.Value.Info;
        else
            current.ShowFigures = false;
            if ~options.Synthetic
                assert(isfile(fullfile(current.NestedRun, "configuration-recommendations.json")), ...
                    'genderRecognition:InvalidRecommendation', ...
                    'The nested run has no saved configuration recommendations. Choose a complete run in option 6 or 7.');
            end
            output = execute("train", current);
            entry = checkNewRun(3, output.Final);
            verifyDemoArtifacts(catalog{1}(rows(1)).Value, catalog{2}(rows(2)).Value, ...
                entry.Value.Info, [], options.Verbosity ~= "summary");
        end
        showDemoModels(entry.Value.Info, entry.Value.Pipelines, true, options.Verbosity);
        if options.ShowFigures
            showDemoPages("Final models", demoPresentation.modelPages(entry.Value.Info, entry.Value.Pipelines), options);
        end
        select(1, current.BaselineRun);
        select(2, current.NestedRun);
        select(3, entry.Path);
    end

    function entry = checkNewRun(stage, run)
        assert(run.Status == "complete" && strlength(run.OutputDirectory) > 0, ...
            'genderRecognition:DemoIncompleteRun', 'The new experiment did not complete. Inspect its diagnostics.');
        [newCatalog, ~, ~] = demoCatalog(options, pinned, cache);
        matches = newCatalog{stage}([newCatalog{stage}.Path] == run.OutputDirectory);
        assert(isscalar(matches) && matches.State == "Verified", ...
            'genderRecognition:DemoIncompleteRun', 'The new experiment could not be verified (%s).', run.OutputDirectory);
        catalog = newCatalog;
        entry = matches;
    end

    function current = imageOptions()
        current = options;
        if strlength(options.ImagePath) == 0
            current.ImagePath = options.ImagePicker(options.MenuInput, options.ShowFigures && usejava('desktop'));
        end
    end

    function path = presentationImage()
        path = options.ImagePath;
        if interactive && path == ""
            fprintf('1. Select a local demonstration image\n0. Skip the optional image demonstration\n');
            if readChoice('Optional image: ', 1) == 1
                current = imageOptions();
                path = current.ImagePath;
                if path == ""
                    fprintf('Image selection cancelled. Continuing the demonstration.\n');
                end
            end
        end
    end

    function output = independent(model, evaluate, optional, recorded)
        pipelineReplay = nargin == 4;
        if ~pipelineReplay
            recorded = "";
        end
        historical = "";
        if optional
            historical = offlineAttempt;
        end
        [attempts, rejected, explicit] = availableAttempts(model, false, recorded, historical);
        if pipelineReplay && explicit && ~isempty(attempts) && ...
                (string(attempts.Value.Status) ~= "complete" || endsWith(attempts.Path, ".incomplete"))
            attempts = attempts([]);
        end
        current = options;
        current.IndependentAttempt = "";
        source = "saved";
        if explicit && isempty(attempts)
            if optional
                output = independentStatus(model, "Incompatible or invalid saved attempt");
                return
            end
            error('genderRecognition:DemoIndependentMismatch', ...
                'The explicitly selected independent attempt could not be used. %s', rejected);
        end
        browsed = false;
        if evaluate && ~explicit
            [current.IndependentAttempt, source, browsed] = testingEvaluation(model);
        elseif pipelineReplay && ~explicit && testing == "Unavailable"
            attempts = attempts(string([attempts.Path]) == recorded);
        elseif optional && ~explicit && ~isempty(attempts) && ...
                (isfolder(options.TestingPath) || isfile(options.TestingPath))
            audit = demoTestingAudit(model.Value.Info, options.TestingPath);
            attempts = attempts(arrayfun(@(entry) matchesTestingDataset(entry.Value, entry.Path, audit), attempts));
        end
        if current.IndependentAttempt == "" && ~isempty(attempts)
            if ~pipelineReplay
                attempts = preferSelectedAttempt(attempts);
            end
            idx = pick(attempts, names(4), optional);
            if idx == 0
                output = independentStatus(model, "Selection Required");
                return
            end
            current.IndependentAttempt = attempts(idx).Path;
        end
        if current.IndependentAttempt == "" && startsWith(testing, "Invalid")
            fprintf('%s\n', testing);
            output = independentStatus(model, "Invalid");
        elseif current.IndependentAttempt == "" && optional && startsWith(testing, "Available")
            output = independentStatus(model, "Pending");
        else
            output = demoIndependent(model.Value.Info, current, false, false, source);
        end
        if output.Status == "complete"
            select(3, model.Path);
            selected(4) = output.OutputDirectory;
            if browsed
                offlineAttempt = output.OutputDirectory;
            elseif evaluate
                offlineAttempt = "";
            end
        elseif rejected ~= ""
            fprintf('Saved attempt status: %s\n', rejected);
        end
    end

    function [directory, source, browsed] = testingEvaluation(model)
        browsed = false;
        info = model.Value.Info;
        fprintf('\nTesting Dataset\nChecking image integrity against the frozen training bundle...\n');
        audit = demoTestingAudit(info, options.TestingPath);
        fprintf(['Directory: %s\nTotal images: %d\nMale images: %d\nFemale images: %d\n' ...
            'Dataset integrity: %s\nTraining/testing overlap: %s\nOfficial eligibility: %s\n' ...
            'Available final models: %d/%d verified\n'], ...
            audit.TestingPath, audit.NumImages, audit.ClassCounts, audit.Status, audit.OverlapStatus, ...
            audit.OfficialEligibilityReason, numel(model.Value.Pipelines), numel(pipelineMethods()));
        if audit.Reason ~= ""
            fprintf('%s\n', audit.Reason);
        end
        saved = availableAttempts(model, true);
        fprintf(['\nEvaluation Mode\n1. Official independent testing\n2. General evaluation\n' ...
            '3. Retrospective validation\n']);
        if ~isempty(saved)
            fprintf('4. Browse saved evaluations (including historical or offline datasets)\n');
        end
        fprintf('0. Return to main menu\n');
        modeChoice = readChoice('Evaluation mode: ', 3 + ~isempty(saved));
        source = "saved";
        if modeChoice == 0
            cancel();
        elseif modeChoice == 4
            directory = saved(pick(saved, "saved testing", false)).Path;
            browsed = true;
            return
        end
        modes = ["official", "general", "retrospective"];
        mode = modes(modeChoice);
        [~, context, folder] = finalInternal.testScope(mode, info.Synthetic);
        assert(audit.Status == "passed", 'genderRecognition:DemoIndependentFailed', ...
            '%s %s. %s [%s]', context, audit.Status, audit.Reason, audit.ErrorID);
        if mode == "official"
            finalInternal.checkDatasetProfile(audit, "testing", info.Synthetic);
            assert(info.Synthetic || audit.OfficialEligible,'genderRecognition:UnexpectedDatasetProfile', ...
                '%s',audit.OfficialEligibilityReason);
        elseif mode == "retrospective"
            fprintf('Retrospective validation is for a historical dataset explicitly selected by the operator.\n');
        end
        matches = arrayfun(@(entry) string(entry.Value.EvaluationMode) == mode && ...
            matchesTestingDataset(entry.Value, entry.Path, audit), saved);
        candidates = saved(matches);
        if confirm("Evaluate using " + context + " and the verified frozen models.", ~isempty(candidates), true)
            directory = candidates(pick(candidates, context, false)).Path;
            return
        end
        run = run_independent_testing(model.Path, options.TestingPath, GeneratePlots=false, ...
            EvaluationMode=mode, OutputDirectory=fullfile(options.OutputDirectory, folder), ...
            ExpectedDatasetSHA256=audit.DecodedSHA256, ExpectedManifestSHA256=info.ManifestSHA256, ...
            Progress=@(message) fprintf('%s\n', message));
        assert(run.Status == "complete", 'genderRecognition:DemoIndependentFailed', ...
            '%s %s. %s [%s] Local attempt: %s', context, run.Status, run.Reason, run.ErrorID, run.OutputDirectory);
        directory = run.OutputDirectory;
        source = "new";
    end

    function showIndependentStatus(output, models, hasModels)
        completed = output.Status == "complete";
        next = "Use option 8 to prepare or select compatible final models.";
        if hasModels && completed
            next = "Use option 12 or 14 to display the completed evaluation.";
        elseif hasModels && startsWith(testing, "Available") && output.Status == "ready"
            next = "Use option 12 to explicitly validate and evaluate the configured testing dataset.";
        elseif hasModels
            next = "Check the reported status and TestingPath before using option 12.";
        end
        notes = [output.Context; "Final models: " + models; "Testing dataset: " + testing; ...
            "Evaluation status: " + output.Status; "Compatible completed attempt: " + string(completed); next];
        fprintf('%s\n', strjoin(notes, newline));
        showDemoPages("Independent testing status", ...
            demoPresentation.page("Status and next action", [0 0], [], notes), options);
    end

    function pages = cvPages(run, mode)
        pages = demoPresentation.evaluationPages(run, capitalize(mode));
        if mode == "nested"
            pages = [pages, demoSearchPages(run, options.Verbosity, options.Verbosity ~= "summary")];
        end
    end

    function output = independentStatus(model, status)
        context = "Official independent testing";
        if model.Value.Info.Synthetic
            context = "Synthetic independent testing";
        end
        fprintf('%s | %s. Independent metrics remain pending for this presentation.\n', context, status);
        output = struct('Context', context, 'Status', lower(status), 'OutputDirectory', "", 'Records', struct([]));
    end

    function [attempts, rejected, explicit] = availableAttempts(model, browse, recorded, historical)
        if nargin < 2
            browse = false;
        end
        % An explicit offline browse survives ordinary fingerprint filtering.
        selectorsForTesting = pinned;
        explicit = pinned(4) ~= "";
        if nargin == 4 && ~explicit && historical ~= ""
            selectorsForTesting(4) = historical;
        end
        entries = demoCatalog(options, selectorsForTesting, cache, model);
        if selectorsForTesting(4) ~= "" && ~explicit
            if entries.State == "Verified" && string(entries.Value.Status) == "complete"
                attempts = entries;
                rejected = "";
                explicit = true;
                return
            end
            entries = demoCatalog(options, pinned, cache, model);
        end
        if nargin == 4 && ~explicit && recorded ~= "" && ~any(string([entries.Path]) == recorded)
            selectorsForTesting(4) = recorded;
            entries = [entries, demoCatalog(options, selectorsForTesting, cache, model)];
        end
        attempts = entries([]);
        rejected = "";
        for entry = entries
            if entry.State ~= "Verified"
                if entry.State ~= "Incompatible" || explicit
                    rejected = entry.State + " (" + entry.Detail + ")";
                end
                continue
            end
            metadata = entry.Value;
            if explicit || (string(metadata.Status) == "complete" && ...
                    (browse || testing == "Unavailable" || samePath(finalInternal.resolvePath(string(metadata.TestingPath)), ...
                    options.TestingPath)))
                attempts(end + 1) = entry; %#ok<AGROW>
            end
        end
    end

    function attempts = preferSelectedAttempt(attempts)
        if selected(4) ~= "" && ~isempty(attempts) && any([attempts.Path] == selected(4))
            attempts = attempts([attempts.Path] == selected(4));
        end
    end

    function output = figures()
        fprintf(['1. Baseline CV\n2. Nested CV\n3. Both compatible CV runs\n4. Saved testing figures and results\n' ...
            '5. Feature extraction and final models\n6. Training inventory and partition from saved CV\n0. Cancel\n']);
        mode = readChoice('Which figures? ', 6);
        if mode == 0
            cancel();
        end
        current = options;
        current.IndependentAttempt = "";
        baseline = struct('OutputDirectory', "");
        nested = baseline;
        extra = repmat(demoPresentation.page(""), 1, 0);
        if mode == 4
            rows = chooseSet(3, sets(3, selected));
            model = catalog{3}(rows(3));
            attempts = availableAttempts(model, true);
            if ~isempty(attempts)
                attempts = attempts(arrayfun(@(entry) string(entry.Value.Status) == "complete", attempts));
            end
            assert(~isempty(attempts), 'genderRecognition:DemoMissingArtifact', ...
                'No completed independent results. Check options 11 and 12.');
            current.IndependentAttempt = attempts(pick(attempts, names(4), false)).Path;
            current.FinalRun = model.Path;
        elseif mode == 5
            rows = chooseSet(3, sets(3, selected));
            model = catalog{3}(rows(3)).Value;
            extra = [demoFeaturePages(model.Info, model.Pipelines, options), ...
                demoPresentation.modelPages(model.Info, model.Pipelines)];
        elseif mode == 6
            stage = 1;
            if isempty(sets(stage, selected))
                stage = 2;
            end
            rows = chooseSet(stage, sets(stage, selected));
            run = catalog{stage}(rows(stage)).Value;
            extra = demoPresentation.preparationPages(run.Partition, "partition", run.Context);
            dataset = run.Metadata.Dataset;
            if isscalar(dataset.ImagesPerSubjectValues)
                inventory = struct('NumImages', dataset.NumImages, 'ClassCounts', dataset.ClassCounts, ...
                    'NumSubjects', sum(dataset.SubjectCounts), 'SubjectCounts', dataset.SubjectCounts, ...
                    'ImagesPerSubjectDistribution', [dataset.ImagesPerSubjectValues, sum(dataset.SubjectCounts)]);
                extra = [demoPresentation.preparationPages(inventory, "dataset", run.Context), extra];
            end
        else
            stages = mode;
            if mode == 3
                stages = 1:2;
            end
            rows = chooseSet(stages, sets(stages, selected));
            if any(stages == 1)
                baseline = catalog{1}(rows(1)).Value;
            end
            if any(stages == 2)
                nested = catalog{2}(rows(2)).Value;
            end
        end
        output = struct('FigureDirectory', demoFigures(current, baseline, nested, extra));
    end

    function rows = sets(stages, paths)
        % Form only combinations compatible with the stages the action needs.
        rows = zeros(1, 3);
        for k = stages
            entries = catalog{k};
            if isempty(entries)
                rows = zeros(0, 3);
                return
            end
            valid = string([entries.State]) == "Verified";
            if paths(k) ~= ""
                valid = valid & [entries.Path] == paths(k);
            end
            indices = find(valid);
            count = size(rows, 1);
            rows = repelem(rows, numel(indices), 1);
            rows(:, k) = repmat(indices(:), count, 1);
        end
        for row = size(rows, 1):-1:1
            if ~compatible(rows(row, :))
                rows(row, :) = [];
            end
        end
    end

    function valid = compatible(row)
        empty = struct('OutputDirectory', "");
        inputs = {empty, empty, []};
        keys = strings(1, 3);
        for k = find(row)
            entry = catalog{k}(row(k));
            keys(k) = entry.Path + "|" + entry.Stamp;
            inputs{k} = entry.Value;
            if k == 3
                inputs{k} = entry.Value.Info;
            end
        end
        key = "combination|" + strjoin(keys, "|");
        if ~isKey(cache, key)
            try
                verifyDemoArtifacts(inputs{:}, [], false);
                cache(key) = "";
            catch cause
                cache(key) = string(cause.message) + " [" + cause.identifier + "]";
            end
        end
        valid = cache(key) == "";
    end

    function row = chooseSet(stages, rows, explicitOffline)
        if nargin < 3
            explicitOffline = false;
        end
        requireSet(stages, rows);
        if ~interactive && size(rows, 1) > 1
            error('genderRecognition:DemoAmbiguousRun', ...
                'Multiple compatible sets. Specify BaselineRun, NestedRun and FinalRun as needed.');
        end
        for k = stages
            indices = unique(rows(:, k), 'stable');
            idx = pick(catalog{k}(indices), names(k), false, explicitOffline);
            rows = rows(rows(:, k) == indices(idx), :);
        end
        row = rows(1, :);
    end

    function requireSet(stages, rows)
        if ~isempty(rows)
            return
        end
        for k = stages
            for entry = catalog{k}
                if entry.State ~= "Verified"
                    fprintf(2, '%s | %s | %s\n', entry.Path, entry.State, entry.Detail);
                end
            end
        end
        error('genderRecognition:DemoMissingArtifact', ...
            ['No compatible saved %s selection. Check options 5 and 6 for CV, ' ...
            'use option 7 to choose matching folds, and use option 8 for final models.'], ...
            strjoin(names(stages), ', '));
    end

    function idx = pick(entries, label, optional, explicitOffline)
        if nargin < 4
            explicitOffline = false;
        end
        idx = 1;
        if numel(entries) == 1 && ~explicitOffline
            return
        end
        if ~interactive
            if optional
                idx = 0;
                return
            end
            error('genderRecognition:DemoAmbiguousRun', ...
                'Multiple compatible %s artifacts. Specify its named selector.', label);
        end
        if explicitOffline
            fprintf('\nExplicitly select a verified frozen model for offline testing:\n');
        else
            fprintf('\nMultiple compatible %s artifacts were found:\n', label);
        end
        for k = 1:numel(entries)
            fprintf('%d. %s (%s)\n', k, entries(k).Path, entries(k).Detail);
        end
        fprintf('0. Cancel\n');
        idx = readChoice('Select an artifact: ', numel(entries));
        if idx == 0 && ~optional
            cancel();
        end
    end

    function select(stage, path)
        old = selected(stage);
        selected(stage) = path;
        if old == path
            return
        end
        if stage <= 2
            other = 3 - stage;
            if pinned(other) == "" && selected(other) ~= "" && isempty(sets(1:2, selected))
                fprintf('Cleared incompatible %s selection. Choose a matching run in option 7.\n', names(other));
                selected(other) = "";
            end
            if pinned(3) == "" && selected(3) ~= "" && ...
                    isempty(sets([find(selected(1:2) ~= ""), 3], selected))
                fprintf('Cleared incompatible final models. Check option 8 for the selected CV runs.\n');
                selected(3) = "";
                if pinned(4) == ""
                    selected(4) = "";
                end
            end
        elseif pinned(4) == ""
            selected(4) = "";
        end
    end

    function reuse = confirm(description, available, canRun)
        fprintf('\n%s\n', description);
        if available
            fprintf('A compatible saved result is available.\n1. Reuse saved result\n');
        else
            fprintf('No compatible completed result was found.\n');
        end
        if canRun
            fprintf('%d. Start a new experiment (confirmed)\n', 1 + available);
        end
        fprintf('0. Cancel\n');
        choice = readChoice('Choose reuse or confirm new computation: ', available + canRun);
        if choice == 0
            cancel();
        end
        reuse = available && choice == 1;
    end

    function requireDirectory()
        assert(isfolder(options.TrainingPath), 'genderRecognition:InvalidDatasetPath', ...
            'Training data folder missing. Check TrainingPath (%s).', options.TrainingPath);
    end

    function requireTraining()
        requireDirectory();
        assert(training.State == "Verified", 'genderRecognition:InvalidDatasetPath', ...
            'Training data could not be verified. Check TrainingPath (%s). %s', options.TrainingPath, training.Detail);
    end

    function value = readChoice(prompt, maximum, default)
        while true
            entry = strip(string(options.MenuInput(prompt)));
            if nargin == 3 && entry == ""
                value = default;
                return
            end
            value = str2double(entry);
            if isscalar(value) && isreal(value) && ismember(value, 0:maximum)
                return
            end
            fprintf('Enter a number from 0 to %d.\n', maximum);
        end
    end
end

function cancel()
error('genderRecognition:DemoCancelled', 'Operation cancelled.');
end

function value = capitalize(value)
name = char(value);
name(1) = upper(name(1));
value = string(name);
end

function same = samePath(a, b)
same = a == b || (ispc && strcmpi(a, b));
end

function showMenu(profile)
fprintf('%s\n', ...
    "============================================================", ...
    "           Gender Recognition Grand Challenge", ...
    "============================================================", "", ...
    "Stage 1 — Data Preparation", "", ...
    " 1. Analyze training dataset", " 2. Analyze five-fold partitioning", "", ...
    "Stage 2 — Feature Extraction", "", ...
    " 3. Analyze PCA features", " 4. Analyze Fisher LDA features", "", ...
    "Stage 3 — Cross-Validation", "", ...
    " 5. Run baseline five-fold cross-validation", " 6. Run nested CV and hyperparameter search", ...
    " 7. Inspect cross-validation results", "", ...
    "Stage 4 — Final Models", "", ...
    " 8. Train final models", " 9. Verify and inspect saved models", "", ...
    "Stage 5 — Testing and Evaluation", "", ...
    "10. Classify one local image", "11. Check independent testing status", ...
    "12. Run independent testing", "", ...
    "Stage 6 — Presentation", "", ...
    "13. Display and export experimental figures", "14. Run complete demonstration", "", ...
    "Stage 7 — Experiment Management", "", "15. Manage and reset experiment results", ...
    "16. Run full experiment pipeline", "Training profile [" + profile + "]", "", ...
    " 0. Exit", "", "============================================================");
end
