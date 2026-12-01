function page = foldROCPage(run)
%FOLDROCPAGE Draw saved outer validation ROC curves by method.
[stage, source] = demoPresentation.cvProvenance(run);
page = demoPresentation.page("Fold ROC", [2 2], @draw, "One ROC curve per held-out outer fold.");
page = demoPresentation.withProvenance(page, stage, source);

    function draw(ax)
        s = demoPresentation.style();
        for k = 1:numel(s.Methods)
            rows = run.Records([run.Records.Method] == s.Methods(k));
            if ~isempty(rows)
                [~, order] = sort([rows.FoldNumber]);
                plotROCCurves(rows(order), ax(k), true);
                grid(ax(k), 'on');
            end
            title(ax(k), s.ShortNames(k));
        end
    end
end
