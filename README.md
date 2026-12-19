# hist-gbm-c (WIP DEMO)

Also not real histogram binning; currently merely downsamples neighbor rows. *Will change*.

## Notes

Binary classification, the model structure should allow for *extending* to multiclass classification. Visualizations (`term-plot`). *Only numerical features*. No missing value handling. Ensemble would be cool.

## References

- Hist bin https://proceedings.neurips.cc/paper_files/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf
- https://link-springer-com.aalto-libproxy.idm.oclc.org/chapter/10.1007/978-3-030-37334-4_4
    - Eq. 4 for greedy information gain computing as node splitting criteria
- https://www-sciencedirect-com.aalto-libproxy.idm.oclc.org/science/article/pii/S0167947301000652?via%3Dihub
- https://en.wikipedia.org/wiki/Information_gain_(decision_tree)
- https://en.wikipedia.org/wiki/Gradient_boosting#Algorithm
- https://github.com/scikit-learn/scikit-learn/blob/f3f51f9b611bf873bd5836748647221480071a87/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py#L541
    - BinMapping
- DT algo https://en.wikipedia.org/wiki/ID3_algorithm
- DT algo 2 https://en.wikipedia.org/wiki/C4.5_algorithm
- MNIST Python https://medium.com/@munish.lohani/100-days-of-ml-day-7-8-classification-9aef15d9b95d
