use crate::tensor::Tensor;

/// Fraction of correctly predicted classes.
///
/// `preds` has shape `[batch, num_classes]` (logits or probabilities),
/// `targets` has shape `[batch]` with class indices.
///
/// NaN logits are handled by the underlying
/// [`Tensor::argmax`](crate::tensor::Tensor::argmax): a row of only NaNs yields
/// class `0`. Use [`top_k_accuracy`] if you need NaN logits to sink to the
/// bottom instead.
///
/// # Panics
///
/// Panics if `preds` is not 2-D, if `targets.len() != preds.dim(0)`, or if
/// `batch` is zero.
pub fn accuracy(preds: &Tensor, targets: &[usize]) -> f32 {
    let batch = preds.dim(0);
    if batch == 0 {
        panic!("accuracy: batch is empty");
    }
    if preds.shape().len() != 2 {
        panic!(
            "accuracy: preds must be 2-D [batch, num_classes], got {:?}",
            preds.shape()
        );
    }
    if targets.len() != batch {
        panic!(
            "accuracy: targets len {} does not match batch size {}",
            targets.len(),
            batch
        );
    }

    let predicted: Vec<usize> = preds.argmax(1);
    let mut correct = 0usize;
    for i in 0..batch {
        if predicted[i] == targets[i] {
            correct += 1;
        }
    }
    correct as f32 / batch as f32
}

/// Fraction of examples whose true class is among the top-`k` logits.
///
/// `preds` has shape `[batch, num_classes]`, `targets` has shape `[batch]`.
///
/// # Panics
///
/// Panics under the same conditions as [`accuracy`], and also if `k` is zero
/// or greater than `num_classes`.
pub fn top_k_accuracy(preds: &Tensor, targets: &[usize], k: usize) -> f32 {
    let batch = preds.dim(0);
    if batch == 0 {
        panic!("top_k_accuracy: batch is empty");
    }
    if preds.shape().len() != 2 {
        panic!(
            "top_k_accuracy: preds must be 2-D [batch, num_classes], got {:?}",
            preds.shape()
        );
    }
    let num_classes = preds.dim(1);
    if k == 0 || k > num_classes {
        panic!(
            "top_k_accuracy: k={} is out of range for num_classes={}",
            k, num_classes
        );
    }
    if targets.len() != batch {
        panic!(
            "top_k_accuracy: targets len {} does not match batch size {}",
            targets.len(),
            batch
        );
    }

    // k == num_classes: every class is in the top-k, so accuracy is 1.0.
    if k == num_classes {
        return 1.0;
    }

    // k == 1 is exactly accuracy — no need to sort.
    if k == 1 {
        return accuracy(preds, targets);
    }

    let data = preds.to_vec();
    // Replace NaN with NEG_INFINITY so NaN logits sink to the bottom and we can
    // use a total ordering for partitioning (select_nth_unstable_by panics on
    // inconsistent comparators).
    let logit = |row_start: usize, c: usize| {
        let v = data[row_start + c];
        if v.is_nan() { f32::NEG_INFINITY } else { v }
    };

    let mut correct = 0usize;
    for (i, &target) in targets.iter().enumerate().take(batch) {
        let row_start = i * num_classes;
        let mut indices: Vec<usize> = (0..num_classes).collect();
        // Partition so the top-k logits end up in indices[0..k] (not sorted,
        // but all >= the element at k-1). Average O(num_classes) per row.
        indices.select_nth_unstable_by(k - 1, |a, b| {
            logit(row_start, *b)
                .partial_cmp(&logit(row_start, *a))
                .expect("logits are finite after NaN replacement; partial_cmp cannot fail")
        });
        if indices[..k].contains(&target) {
            correct += 1;
        }
    }
    correct as f32 / batch as f32
}

/// Confusion matrix of shape `[num_classes, num_classes]`.
///
/// Rows are true classes, columns are predicted classes.
///
/// ```
/// use fastnn::nn::metrics::ConfusionMatrix;
/// use fastnn::tensor::Tensor;
///
/// let mut cm = ConfusionMatrix::new(2);
/// let logits = Tensor::from_vec(
///     vec![0.9, 0.1, 0.2, 0.8],
///     &[2, 2],
/// );
/// cm.add(&logits, &[0, 1]);
/// assert_eq!(cm.matrix(), &vec![vec![1, 0], vec![0, 1]]);
/// ```
pub struct ConfusionMatrix {
    num_classes: usize,
    matrix: Vec<Vec<usize>>,
}

impl ConfusionMatrix {
    pub fn new(num_classes: usize) -> Self {
        ConfusionMatrix {
            num_classes,
            matrix: vec![vec![0usize; num_classes]; num_classes],
        }
    }

    /// Number of classes the matrix was created with.
    pub fn num_classes(&self) -> usize {
        self.num_classes
    }

    /// Read-only view of the confusion matrix (`[num_classes][num_classes]`).
    pub fn matrix(&self) -> &[Vec<usize>] {
        &self.matrix
    }

    /// Add one batch of predictions to the matrix.
    ///
    /// Panics on non-2-D `preds` or if `targets.len() != preds.dim(0)`.
    /// An empty batch is a no-op (no panic).
    pub fn add(&mut self, preds: &Tensor, targets: &[usize]) {
        let batch = preds.dim(0);
        if preds.shape().len() != 2 {
            panic!(
                "ConfusionMatrix::add: preds must be 2-D [batch, num_classes], got {:?}",
                preds.shape()
            );
        }
        if targets.len() != batch {
            panic!(
                "ConfusionMatrix::add: targets len {} does not match batch size {}",
                targets.len(),
                batch
            );
        }

        let predicted = preds.argmax(1);
        for i in 0..batch {
            let true_class = targets[i];
            let pred_class = predicted[i];
            if true_class >= self.num_classes || pred_class >= self.num_classes {
                panic!(
                    "ConfusionMatrix::add: class index out of range (true={}, pred={}, num_classes={})",
                    true_class, pred_class, self.num_classes
                );
            }
            self.matrix[true_class][pred_class] += 1;
        }
    }

    /// Sum of all entries (total examples seen).
    pub fn total(&self) -> usize {
        self.matrix
            .iter()
            .map(|row| row.iter().sum::<usize>())
            .sum()
    }

    /// Precision for class `class`: TP / (TP + FP).
    pub fn precision(&self, class: usize) -> f32 {
        if class >= self.num_classes {
            panic!(
                "ConfusionMatrix::precision: class {} out of range for {} classes",
                class, self.num_classes
            );
        }
        let tp = self.matrix[class][class];
        let col_sum: usize = self.matrix.iter().map(|row| row[class]).sum();
        if col_sum == 0 {
            return 0.0;
        }
        tp as f32 / col_sum as f32
    }

    /// Recall for class `class`: TP / (TP + FN).
    pub fn recall(&self, class: usize) -> f32 {
        if class >= self.num_classes {
            panic!(
                "ConfusionMatrix::recall: class {} out of range for {} classes",
                class, self.num_classes
            );
        }
        let tp = self.matrix[class][class];
        let row_sum: usize = self.matrix[class].iter().sum();
        if row_sum == 0 {
            return 0.0;
        }
        tp as f32 / row_sum as f32
    }

    /// F1 score for class `class`.
    pub fn f1(&self, class: usize) -> f32 {
        let p = self.precision(class);
        let r = self.recall(class);
        if p == 0.0 && r == 0.0 {
            return 0.0;
        }
        2.0 * p * r / (p + r)
    }

    /// Macro-F1: mean F1 over all classes.
    pub fn macro_f1(&self) -> f32 {
        if self.num_classes == 0 {
            return 0.0;
        }
        (0..self.num_classes).map(|c| self.f1(c)).sum::<f32>() / self.num_classes as f32
    }

    /// Macro precision: mean over all classes.
    pub fn macro_precision(&self) -> f32 {
        if self.num_classes == 0 {
            return 0.0;
        }
        (0..self.num_classes)
            .map(|c| self.precision(c))
            .sum::<f32>()
            / self.num_classes as f32
    }

    /// Macro recall: mean over all classes.
    pub fn macro_recall(&self) -> f32 {
        if self.num_classes == 0 {
            return 0.0;
        }
        (0..self.num_classes).map(|c| self.recall(c)).sum::<f32>() / self.num_classes as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Tensor;

    #[test]
    fn accuracy_perfect() {
        let logits = Tensor::from_vec(vec![0.1, 0.9, 0.0, 0.8], &[2, 2]);
        let targets = [1, 1];
        assert!((accuracy(&logits, &targets) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn accuracy_zero() {
        // both predictions wrong: argmax of each row is 1, but targets are 0
        let logits = Tensor::from_vec(vec![0.1, 0.9, 0.2, 0.8], &[2, 2]);
        let targets = [0, 0];
        assert!((accuracy(&logits, &targets) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn accuracy_partial() {
        let logits = Tensor::from_vec(vec![0.9, 0.1, 0.2, 0.8], &[2, 2]);
        let targets = [0, 1];
        assert!((accuracy(&logits, &targets) - 1.0).abs() < 1e-6);

        let targets = [0, 0];
        assert!((accuracy(&logits, &targets) - 0.5).abs() < 1e-6);
    }

    #[test]
    #[should_panic(expected = "batch is empty")]
    fn accuracy_empty_batch_panics() {
        let logits = Tensor::from_vec(vec![], &[0, 2]);
        let targets: [usize; 0] = [];
        accuracy(&logits, &targets);
    }

    #[test]
    #[should_panic(expected = "preds must be 2-D")]
    fn accuracy_non_2d_panics() {
        let logits = Tensor::from_vec(vec![0.1, 0.9, 0.0], &[3]);
        let targets = [0, 1, 2];
        accuracy(&logits, &targets);
    }

    #[test]
    fn top_k_accuracy_k1_equals_accuracy() {
        let logits = Tensor::from_vec(vec![0.1, 0.9, 0.0, 0.8, 0.7, 0.3], &[3, 2]);
        let targets = [1, 1, 0];
        assert!((top_k_accuracy(&logits, &targets, 1) - accuracy(&logits, &targets)).abs() < 1e-6);
    }

    #[test]
    fn top_k_accuracy_k2_all() {
        let logits = Tensor::from_vec(vec![0.1, 0.9, 0.0, 0.8], &[2, 2]);
        let targets = [0, 1];
        assert!((top_k_accuracy(&logits, &targets, 2) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn top_k_accuracy_partial() {
        let logits = Tensor::from_vec(vec![0.9, 0.1, 0.8, 0.2, 0.6, 0.4], &[3, 2]);
        let targets = [0, 1, 0];
        assert!((top_k_accuracy(&logits, &targets, 1) - (2.0 / 3.0)).abs() < 1e-6);
        assert!((top_k_accuracy(&logits, &targets, 2) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn top_k_accuracy_nan_sinks() {
        // NaN logit should never be in the top-k.
        let logits = Tensor::from_vec(vec![f32::NAN, 0.9], &[1, 2]);
        let targets = [0];
        assert!((top_k_accuracy(&logits, &targets, 1) - 0.0).abs() < 1e-6);
        assert!((top_k_accuracy(&logits, &targets, 2) - 1.0).abs() < 1e-6);
    }

    #[test]
    #[should_panic(expected = "k=0 is out of range")]
    fn top_k_accuracy_k_zero_panics() {
        let logits = Tensor::from_vec(vec![0.1, 0.9], &[1, 2]);
        let targets = [0];
        top_k_accuracy(&logits, &targets, 0);
    }

    #[test]
    #[should_panic(expected = "batch is empty")]
    fn top_k_accuracy_empty_batch_panics() {
        let logits = Tensor::from_vec(vec![], &[0, 2]);
        let targets: [usize; 0] = [];
        top_k_accuracy(&logits, &targets, 1);
    }

    #[test]
    #[should_panic(expected = "preds must be 2-D")]
    fn top_k_accuracy_non_2d_panics() {
        let logits = Tensor::from_vec(vec![0.1, 0.9, 0.0], &[3]);
        let targets = [0, 1, 2];
        top_k_accuracy(&logits, &targets, 1);
    }

    #[test]
    fn confusion_matrix_perfect() {
        let mut cm = ConfusionMatrix::new(2);
        let logits = Tensor::from_vec(vec![0.9, 0.1, 0.2, 0.8, 0.7, 0.3, 0.4, 0.6], &[4, 2]);
        let targets = [0, 1, 0, 1];
        cm.add(&logits, &targets);
        assert_eq!(cm.total(), 4);
        assert_eq!(cm.matrix(), &vec![vec![2, 0], vec![0, 2]]);
        assert!((cm.precision(0) - 1.0).abs() < 1e-6);
        assert!((cm.recall(0) - 1.0).abs() < 1e-6);
        assert!((cm.f1(0) - 1.0).abs() < 1e-6);
        assert!((cm.macro_f1() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn confusion_matrix_imperfect() {
        let mut cm = ConfusionMatrix::new(2);
        // row 0 (true=0): pred 0 once, pred 1 once
        // row 1 (true=1): pred 0 once, pred 1 once
        let logits = Tensor::from_vec(vec![0.9, 0.1, 0.1, 0.9, 0.9, 0.1, 0.1, 0.9], &[4, 2]);
        cm.add(&logits, &[0, 0, 1, 1]);
        assert_eq!(cm.total(), 4);
        assert!((cm.precision(0) - 0.5).abs() < 1e-6);
        assert!((cm.recall(0) - 0.5).abs() < 1e-6);
        assert!((cm.f1(0) - 0.5).abs() < 1e-6);
        assert!((cm.macro_f1() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn confusion_matrix_zero_division() {
        let cm = ConfusionMatrix::new(2);
        // class 1 never predicted nor targeted
        assert_eq!(cm.precision(1), 0.0);
        assert_eq!(cm.recall(1), 0.0);
        assert_eq!(cm.f1(1), 0.0);
        assert_eq!(cm.macro_precision(), 0.0);
        assert_eq!(cm.macro_recall(), 0.0);
        assert_eq!(cm.macro_f1(), 0.0);
    }

    #[test]
    #[should_panic(expected = "class index out of range")]
    fn confusion_matrix_add_oob_panics() {
        let mut cm = ConfusionMatrix::new(2);
        let logits = Tensor::from_vec(vec![0.9, 0.1], &[1, 2]);
        cm.add(&logits, &[5]);
    }
}
