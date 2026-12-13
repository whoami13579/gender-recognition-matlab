function directory = newRunDirectory(outputRoot)
%NEWRUNDIRECTORY Create a new, never-reused run directory under OUTPUTROOT.
stamp = string(datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyyMMdd''T''HHmmss''Z'''));
suffix = extractBefore(string(char(java.util.UUID.randomUUID())), 9);
directory = fullfile(outputRoot, "run-" + stamp + "-" + suffix);
assert(~isfolder(directory), 'optlda:RunExists', 'Refusing to reuse an existing run directory.');
mkdir(directory);
end
