function result = demoMenu(options, execute, action)
% Keep explicit selectors pinned and commit successful menu selections in memory.
interactive = nargin < 3;
configuredTraining = options.TrainingPath;
configuredTesting = options.TestingPath;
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
    showMenu();
    menuChoice = readChoice('Choice: ', 14);
    if menuChoice == 0
        for selectorIndex = 1:4
            result.(selectors(selectorIndex)) = selected(selectorIndex);
        end
        result.LastResult = last;
        return
    end
    previous = selected;
    try
        operationResult = dispatch(menuChoice);
        if ~isempty(fieldnames(operationResult))
            last = operationResult;
        end
    catch cause
        selected = previous;
        if strcmp(cause.identifier, 'genderRecognition:DemoCancelled')
            fprintf('Cancelled. Returning to the main menu.\n');
        else
            fprintf(2, '%s [%s]\nReturning to the main menu.\n', cause.message, cause.identifier);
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
        finalStatus = stageStatus(3, modelChoices, "Ready (4/4)");
        independentStatus = "Pending";
        if size(modelChoices, 1) == 1
            [attempts, rejected] = availableAttempts(catalog{3}(modelChoices(1, 3)));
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
        switch choice
            case 1
                requireDirectory();
                output.Dataset = run_dataset_analysis(options.TrainingPath);
            case 2
                requireDirectory();
                output.Partition = run_partition_analysis(options.TrainingPath);
            case 3
                requireDirectory();
                output.PCA = run_pca_analysis(options.TrainingPath, struct(), struct(), [], options.ShowFigures);
            case 4
                requireDirectory();
                output.LDA = run_lda_analysis(options.TrainingPath);
            case {5, 6}
                output = runCV(choice - 4);
            case 7
                output = inspectCV();
            case 8
                output = train();
            case {9, 10, 11, 12}
                rows = chooseSet(3, sets(3, selected));
                model = catalog{3}(rows(3));
                output.Final = model.Value.Info;
                switch choice
                    case 9
                        showDemoModels(output.Final, model.Value.Pipelines, true);
                    case 10
                        current = imageOptions();
                        if current.ImagePath == ""
                            cancel();
                        end
                        showDemoModels(output.Final, model.Value.Pipelines, false);
                        output.Prediction = demoImage(model.Value.Pipelines, current);
                    otherwise
                        output.Independent = independent(model, choice == 12, false);
                end
                select(3, model.Path);
            case 13
                output = figures();
            case 14
                rows = chooseSet(1:3, sets(1:3, selected));
                baseline = catalog{1}(rows(1));
                nested = catalog{2}(rows(2));
                model = catalog{3}(rows(3));
                output = demoComplete(baseline.Value, nested.Value, model.Value, options, ...
                    @presentationImage, @() independent(model, false, true), interactive);
                select(1, baseline.Path);
                select(2, nested.Path);
                select(3, model.Path);
        end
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
            showDemoCV(entry.Value, modes(stage), options.FoldDetails);
            output.(capitalize(modes(stage))) = entry.Value;
        else
            output = execute(modes(stage), options);
            run = output.(capitalize(modes(stage)));
            entry = checkNewRun(stage, run);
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
            showDemoCV(entry.Value, modes(k), true);
            output.(capitalize(modes(k))) = entry.Value;
            select(k, entry.Path);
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
            showDemoModels(output.Final, entry.Value.Pipelines, true);
        else
            if ~options.Synthetic
                assert(isfile(fullfile(current.NestedRun, "configuration-recommendations.json")), ...
                    'genderRecognition:InvalidRecommendation', ...
                    'The nested run has no saved configuration recommendations. Choose a complete run in option 6 or 7.');
            end
            output = execute("train", current);
            entry = checkNewRun(3, output.Final);
            verifyDemoArtifacts(catalog{1}(rows(1)).Value, catalog{2}(rows(2)).Value, entry.Value.Info);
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
            current.ImagePath = options.ImagePicker(options.MenuInput, usejava('awt') && usejava('desktop'));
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

    function output = independent(model, evaluate, optional)
        [attempts, rejected, explicit] = availableAttempts(model);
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
        if evaluate && (~explicit || string(attempts.Value.Status) == "complete")
            canRun = startsWith(testing, "Available") && ~model.Value.Info.TrainingIntegrityDefect && ...
                ~samePath(options.TestingPath, model.Value.Info.TrainingPath) && ~explicit;
            if ~canRun && isempty(attempts)
                fprintf('Check TestingPath (%s) and the training integrity audit before using option 12.\n', options.TestingPath);
            elseif ~confirm("Evaluate the configured independent dataset with the four frozen models.", ...
                    ~isempty(attempts), canRun)
                run = run_independent_testing(model.Path, options.TestingPath, GeneratePlots=false, ...
                    OutputDirectory=fullfile(options.OutputDirectory, "independent-test"));
                assert(run.Status == "complete", 'genderRecognition:DemoIndependentFailed', ...
                    'Independent testing %s. %s [%s] Local attempt: %s', ...
                    run.Status, run.Reason, run.ErrorID, run.OutputDirectory);
                current.IndependentAttempt = run.OutputDirectory;
                source = "new";
            end
        end
        if current.IndependentAttempt == "" && ~isempty(attempts)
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
            if options.ShowFigures
                ax = plotROCCurves(output.Records);
                title(ax, output.Context + " ROC");
            end
        elseif rejected ~= ""
            fprintf('Saved attempt status: %s\n', rejected);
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

    function [attempts, rejected, explicit] = availableAttempts(model)
        entries = demoCatalog(options, pinned, cache, model);
        attempts = entries([]);
        rejected = "";
        explicit = pinned(4) ~= "";
        for entry = entries
            if entry.State ~= "Verified"
                if entry.State ~= "Incompatible" || explicit
                    rejected = entry.State + " (" + entry.Detail + ")";
                end
                continue
            end
            metadata = entry.Value;
            if explicit || (string(metadata.Status) == "complete" && ...
                    (testing == "Unavailable" || samePath(finalInternal.resolvePath(string(metadata.TestingPath)), ...
                    options.TestingPath)))
                attempts(end + 1) = entry; %#ok<AGROW>
            end
        end
        if selected(4) ~= "" && ~isempty(attempts) && any([attempts.Path] == selected(4))
            attempts = attempts([attempts.Path] == selected(4));
        end
    end

    function output = figures()
        fprintf('1. Baseline CV\n2. Nested CV\n3. Both compatible CV runs\n4. Saved independent testing\n0. Cancel\n');
        mode = readChoice('Which figures? ', 4);
        if mode == 0
            cancel();
        end
        current = options;
        current.IndependentAttempt = "";
        baseline = struct('OutputDirectory', "");
        nested = baseline;
        if mode == 4
            rows = chooseSet(3, sets(3, selected));
            model = catalog{3}(rows(3));
            attempts = availableAttempts(model);
            if ~isempty(attempts)
                attempts = attempts(arrayfun(@(entry) string(entry.Value.Status) == "complete", attempts));
            end
            assert(~isempty(attempts), 'genderRecognition:DemoMissingArtifact', ...
                'No completed independent results. Check options 11 and 12.');
            current.IndependentAttempt = attempts(pick(attempts, names(4), false)).Path;
            current.FinalRun = model.Path;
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
        output = struct('FigureDirectory', demoFigures(current, baseline, nested));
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

    function row = chooseSet(stages, rows)
        requireSet(stages, rows);
        if ~interactive && size(rows, 1) > 1
            error('genderRecognition:DemoAmbiguousRun', ...
                'Multiple compatible sets. Specify BaselineRun, NestedRun and FinalRun as needed.');
        end
        for k = stages
            indices = unique(rows(:, k), 'stable');
            idx = pick(catalog{k}(indices), names(k), false);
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

    function idx = pick(entries, label, optional)
        idx = 1;
        if numel(entries) == 1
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
        fprintf('\nMultiple compatible %s artifacts were found:\n', label);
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

    function value = readChoice(prompt, maximum)
        while true
            value = str2double(strip(string(options.MenuInput(prompt))));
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

function showMenu()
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
    " 0. Exit", "", "============================================================");
end
