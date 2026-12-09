function runs = pipelineHistory(output)
% Newest first. An interrupted or malformed manifest cannot hide older runs.
entries = dir(fullfile(output, 'full-pipeline', 'run-*'));
runs = {};
times = strings(1, 0);
for entry = entries([entries.isdir]).'
    if endsWith(entry.name, '.incomplete')
        continue
    end
    directory = fullfile(entry.folder, entry.name);
    try
        m = readPipelineManifest(directory);
        stage = find(strlength(string({m.Stages.StartedUTC})) > 0, 1, 'last');
        assert(~isempty(stage), 'The journal contains no started stage.');
        stamp = string(m.Stages(stage).EndedUTC);
        if stamp == ""
            stamp = string(m.Stages(stage).StartedUTC);
        end
        times(end+1) = stamp; %#ok<AGROW>
        runs{end+1} = m; %#ok<AGROW>
    catch cause
        fprintf(2, 'Skipping invalid pipeline manifest %s (%s).\n', directory, cause.message);
    end
end
% Restoring a backup changes file modification times, but not the recorded UTC times.
[~, order] = sort(times, 'descend');
runs = runs(order);
end
