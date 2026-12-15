# Reading the learners

Load an export with `learner_reader.load(path)`. For the returned learner `x`, its ordered class names are `x.dls.loaders[0].dataset.tls.items[1].tfms.fs.items[1].vocab.items.items`. Keep that order. For example, `["oak", "elm"]` remains `["oak", "elm"]`.
