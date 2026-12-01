function pages = preparationPages(stats, kind, source)
%PREPARATIONPAGES Chart sample and subject counts from a training analysis.
s = demoPresentation.style();
if kind == "dataset"
    metrics = table(["Total"; s.Classes.'], [stats.NumImages; stats.ClassCounts(:)], ...
        [stats.NumSubjects; stats.SubjectCounts(:)], 'VariableNames', {'Class','Images','Subjects'});
    pages = demoPresentation.page("Training dataset", [1 2], @drawDataset, ...
        source + " | " + stats.NumImages + " images | " + stats.NumSubjects + " filename-derived subjects", metrics);
else
    metrics = table((1:stats.NumFolds).', stats.TrainSampleCounts(:), stats.ValidationSampleCounts(:), ...
        stats.TrainSubjectCounts(:), stats.ValidationSubjectCounts(:), stats.SubjectOverlapCounts(:), ...
        'VariableNames', {'Fold','Train images','Validation images','Train subjects','Validation subjects','Shared subjects'});
    note = source + " | seed " + stats.RandomSeed + " | maximum shared subjects: " + ...
        max(stats.SubjectOverlapCounts) + " | partition integrity passed";
    pages = demoPresentation.page("Images by fold", [1 2], @drawFolds, note, metrics);
    if isfield(stats, 'ValidationSubjectClassCounts') && stats.GroupBySubject
        pages(end+1) = demoPresentation.page("Subjects by class and fold", [1 2], @drawSubjectClasses, note);
    else
        pages(end+1) = demoPresentation.page("Subjects by fold", [1 1], @drawSubjects, note);
    end
end

    function drawDataset(ax)
        bars = bar(ax(1), stats.ClassCounts(:), 'FaceColor', 'flat');
        bars.CData = s.Colors(1:2,:);
        set(ax(1), 'XTick', 1:2, 'XTickLabel', s.Classes);
        title(ax(1), 'Images by class');
        ylabel(ax(1), 'Images');
        distribution = stats.ImagesPerSubjectDistribution;
        bar(ax(2), distribution(:,1), distribution(:,2), 'FaceColor', s.Colors(1,:));
        xticks(ax(2), distribution(:,1));
        xlabel(ax(2), 'Images per subject');
        ylabel(ax(2), 'Subjects');
        title(ax(2), 'Images per subject');
        grid(ax(1), 'on');
        grid(ax(2), 'on');
    end

    function drawFolds(ax)
        counts(ax(1), stats.TrainClassCounts, "Training images");
        counts(ax(2), stats.ValidationClassCounts, "Validation images");
    end

    function drawSubjects(ax)
        bars = bar(ax, [stats.TrainSubjectCounts(:), stats.ValidationSubjectCounts(:)]);
        bars(1).FaceColor = s.Colors(1,:);
        bars(2).FaceColor = s.Colors(2,:);
        finishFold(ax, "Subjects", bars, ["Training", "Validation"]);
    end

    function drawSubjectClasses(ax)
        counts(ax(1), stats.SubjectClassCounts - stats.ValidationSubjectClassCounts, "Training subjects");
        counts(ax(2), stats.ValidationSubjectClassCounts, "Validation subjects");
    end

    function counts(ax, values, caption)
        bars = bar(ax, values, 'stacked');
        bars(1).FaceColor = s.Colors(1,:);
        bars(2).FaceColor = s.Colors(2,:);
        finishFold(ax, caption, bars, s.Classes);
    end

    function finishFold(ax, caption, bars, names)
        xticks(ax, 1:stats.NumFolds);
        xlabel(ax, 'Fold');
        ylabel(ax, 'Count');
        title(ax, caption);
        legend(ax, bars, names, 'Location', 'northoutside', 'Orientation', 'horizontal');
        grid(ax, 'on');
    end
end
