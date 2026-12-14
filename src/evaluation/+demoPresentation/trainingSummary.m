function note = trainingSummary(stats)
name = "Course-profile training dataset";
switch string(stats.TrainingProfile)
    case "general"
        name = "General real training dataset";
    case "synthetic"
        name = "Synthetic fixture training dataset";
end
note = name + " (" + stats.NumImages + " images) | M/F: " + stats.ClassCounts(1) + "/" + ...
    stats.ClassCounts(2) + " images, " + stats.SubjectCounts(1) + "/" + stats.SubjectCounts(2) + " subjects";
end
