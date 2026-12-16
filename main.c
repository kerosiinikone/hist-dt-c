#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ARENA_IMPLEMENTATION
#include "arena.h"

// NOTE: make configurable
// mat_load_from

#define FEATURE_DIM 13
#define ROWS 506
// TODO: check that N of bins is always within row N
#define DEFAULT_BINS 200
#define DEFAULT_MAX_DEPTH 5
#define HOLDOUT_LENGTH 130
#define PRUNE_LENGTH 130
#define EPSILON 1e-6

typedef struct {
  uint32_t rows, cols;
  float *data;
} Matrix;

float mat_get(Matrix *input, uint32_t row, uint32_t col) {
  assert(row >= 0 && row < input->rows);
  assert(col >= 0 && col < input->cols);
  return input->data[row * input->cols + col];
}

void mat_set(Matrix *input, uint32_t row, uint32_t col, float val) {
  assert(row >= 0 && row < input->rows);
  assert(col >= 0 && col < input->cols);
  input->data[row * input->cols + col] = val;
}

Matrix *mat_get_row_full(Matrix *input, uint32_t row) {
  Matrix *row_mat = (Matrix *)malloc(sizeof(Matrix));
  row_mat->cols = input->cols;
  row_mat->rows = 1;
  row_mat->data = malloc(sizeof(float) * row_mat->cols);
	// Matrix *row_mat = mat_create();
  for (uint32_t col = 0; col < input->cols; col++) {
    mat_set(row_mat, 0, col, mat_get(input, row, col));
  }
  return row_mat;
}

float *mat_get_col(Matrix *input, uint32_t col) {
  assert(col < input->cols);
  float *col_vals = malloc(sizeof(float) * input->rows);
  for (uint32_t row = 0; row < input->rows; row++) {
    col_vals[row] = mat_get(input, row, col);
  }
  return col_vals;
}

typedef struct {
  Matrix *base;
  Matrix *ext;
} MatrixTuple;

Matrix *mat_hstack(Matrix *base, Matrix *ext) {
  assert(base->rows == ext->rows);
  // Helper for matrix creation
  Matrix *stacked_mat = (Matrix *)malloc(sizeof(Matrix));
  stacked_mat->cols = base->cols + ext->cols;
  stacked_mat->rows = base->rows;
  stacked_mat->data =
      malloc(sizeof(float) * stacked_mat->cols * stacked_mat->rows);

  for (uint32_t row = 0; row < stacked_mat->rows; row++)
    for (uint32_t col = 0; col < stacked_mat->cols; col++) {
      float val = col < base->cols ? mat_get(base, row, col)
                                   : mat_get(ext, row, col - base->cols);
      mat_set(stacked_mat, row, col, val);
    }

  return stacked_mat;
}

// Document the split idx place
MatrixTuple mat_hsplit(Matrix *input, uint32_t split_idx) {
  assert(split_idx < input->cols);

  Matrix *base = (Matrix *)malloc(sizeof(Matrix));
  base->cols = split_idx;
  base->rows = input->rows;
  base->data = malloc(sizeof(float) * base->cols * base->rows);

  Matrix *ext = (Matrix *)malloc(sizeof(Matrix));
  ext->cols = input->cols - (split_idx);
  ext->rows = input->rows;
  ext->data = malloc(sizeof(float) * ext->cols * ext->rows);

  for (uint32_t row = 0; row < input->rows; row++)
    for (uint32_t col = 0; col < input->cols; col++) {
      if (col < split_idx) {
        mat_set(base, row, col, mat_get(input, row, col));
      } else {
        mat_set(ext, row, col - split_idx, mat_get(input, row, col));
      }
    }

  return (MatrixTuple){
      .base = base,
      .ext = ext,
  };
}

typedef enum { SELECT_EQUAL, SELECT_GT, SELECT_LTE } Select_Type;

typedef struct {
  uint32_t filter_col;
  float threshold;
  Select_Type type;
} Select_Args;

Matrix *mat_subselect(Matrix *input, Select_Args args) {
  assert(args.filter_col < input->cols);

  uint32_t cols = input->cols;
  uint32_t rows = input->rows;
  uint32_t offset = 0;
  uint32_t n_rows = 0;

	// todo
  float *copied = arena_alloc(a, sizeof(float) * cols * rows);
  for (uint32_t row = 0; row < rows; row++) {
    float val = mat_get(input, row, args.filter_col);
    switch (args.type) {
    case SELECT_EQUAL: {
      if (val == args.threshold) {
        memcpy(copied + offset, input->data + row * input->cols,
               cols * sizeof(float));
        offset += cols;
        n_rows++;
      }
    } break;
    case SELECT_GT: {
      if (val > args.threshold) {
        memcpy(copied + offset, input->data + row * input->cols,
               cols * sizeof(float));
        offset += cols;
        n_rows++;
      }
    } break;
    case SELECT_LTE: {
      if (val <= args.threshold) {
        memcpy(copied + offset, input->data + row * input->cols,
               cols * sizeof(float));
        offset += cols;
        n_rows++;
      }
    } break;
    }
  }

  Matrix *sub_mat = (Matrix *)malloc(sizeof(Matrix));
  sub_mat->cols = cols;
  sub_mat->rows = n_rows;
  sub_mat->data = malloc(sizeof(float) * cols * n_rows);

  memcpy(sub_mat->data, copied, sizeof(float) * cols * n_rows);

  return sub_mat;
}

// Combine -> generic wrapper loop?
void bin_map_c(Matrix *bm, Matrix *input) {
  uint32_t bins = bm->rows;
  assert(bins > 0 && input->rows >= bins && bm->cols == input->cols);

  for (uint32_t b = 0; b < bins; b++) {
    uint32_t start = (uint32_t)b * input->rows / bins;
    uint32_t end = (uint32_t)(b + 1) * input->rows / bins;
    uint32_t n_in = end - start;

    for (uint32_t col = 0; col < input->cols; col++) {
      double sum = 0.0;
      for (uint32_t row = start; row < end; row++) {
        sum += mat_get(input, row, col);
      }
      mat_set(bm, b, col, sum / (double)n_in);
    }
  }
}

void bin_map_d(Matrix *bm, Matrix *input) {
  uint32_t bins = bm->rows;
  assert(bins > 0 && input->rows >= bins && bm->cols == input->cols);

  for (uint32_t b = 0; b < bins; b++) {
    uint32_t start = (uint32_t)b * input->rows / bins;
    uint32_t end = (uint32_t)(b + 1) * input->rows / bins;
    uint32_t n_in = end - start;

    for (uint32_t col = 0; col < input->cols; col++) {
      uint32_t ones = 0;
      for (uint32_t row = start; row < end; row++) {
        ones += (mat_get(input, row, col) != 0.0f);
      }
      mat_set(bm, b, col, ones * 2 >= n_in ? 1.0f : 0.0f);
    }
  }
}

typedef struct {
  bool is_leaf;
  // Threshold
  float value;
  // Pred
  float pred;
  uint32_t col;

  struct Node *left, *right;
} Node;

// TODO: how structure bin-class / regression task model hierarchy?
typedef struct {
  uint32_t max_depth;
  // NOTE: not enforced
  uint32_t max_leaf_count;

  // TEMPORARY
  bool is_regr;

  Node *root;
} Model;

float entropy_calc_binary(Matrix *dataset) {
  double entropy = 0.0f;
  uint32_t ones = 0, zeros = 0;

  for (uint32_t row = 0; row < dataset->rows; row++) {
    // Allow for small floating point error -> configurable
    if (fabsf(mat_get(dataset, row, dataset->cols - 1)) < EPSILON) {
      zeros++;
    } else {
      ones++;
    }
  }

  double p0 = (double)zeros / dataset->rows;
  double p1 = (double)ones / dataset->rows;
  entropy -= (p0 * log2(p0) + p1 * log2(p1));

  return entropy;
}

int compare(const void *a, const void *b) { return (*(int *)a - *(int *)b); }

float median(float *vals, uint32_t n) {
  qsort(vals, n, sizeof(int), compare);
  return n % 2 == 0 ? (vals[n / 2 - 1] + vals[n / 2]) / 2.0 : vals[n / 2];
}

float mean(float *vals, uint32_t n) {
  double sum = 0.0;
  for (uint32_t i = 0; i < n; i++) {
    sum += vals[i];
  }
  return sum / n;
}

uint32_t max_information_gain_col(Matrix *dataset, bool *feature_set) {
  float *inf_gains = malloc(sizeof(float) * dataset->cols);
  for (uint32_t i = 0; i < dataset->cols; i++)
    inf_gains[i] = -INFINITY;

  float base_entropy = entropy_calc_binary(dataset);

  for (uint32_t i = 0; i < dataset->cols - 1; i++) {
    if (feature_set[i]) {
      float *col = mat_get_col(dataset, i);
      float th = median(col, dataset->rows);

      Matrix *left_sub = mat_subselect(
          dataset,
          (Select_Args){.filter_col = i, .threshold = th, .type = SELECT_LTE});
      Matrix *right_sub = mat_subselect(
          dataset,
          (Select_Args){.filter_col = i, .threshold = th, .type = SELECT_GT});

      float w_left = (float)left_sub->rows / dataset->rows;
      float w_right = (float)right_sub->rows / dataset->rows;
      float ent_left = entropy_calc_binary(left_sub);
      float ent_right = entropy_calc_binary(right_sub);

      inf_gains[i] = base_entropy - ent_left * w_left - ent_right * w_right;
    }
  }

  float max = inf_gains[0];
  uint32_t max_idx = 0;
  for (uint32_t i = 1; i < dataset->cols - 1; i++) {
    if (inf_gains[i] > max) {
      max = inf_gains[i];
      max_idx = i;
    }
  }

  return max_idx;
}

// Generic node split?
void node_split_binary(Node *node, Matrix *input_sub, bool *feature_set,
                       uint32_t depth_l) {
  if (input_sub->rows == 0) {
    node->is_leaf = true;
    return;
  }

  uint32_t label_sum = 0;
  for (uint32_t i = 0; i < input_sub->rows; i++)
    label_sum += mat_get(input_sub, i, input_sub->cols - 1);

  if (label_sum == input_sub->rows) {
    node->is_leaf = true;
    node->pred = 1.0f;
    return;
  } else if (label_sum == 0) {
    node->is_leaf = true;
    node->pred = 0.0f;
    return;
  }
  if (depth_l == 0) {
    node->is_leaf = true;
    // MACRO?
    node->pred = label_sum * 2 >= input_sub->rows / 2 ? 1.0f : 0.0f;
    return;
  }

  // No more attributes to be selected
  bool *attr = feature_set;
  uint32_t j = 0;
  while (!attr[j] && j < input_sub->cols - 1)
    j++;
  if (j >= input_sub->cols - 1) {
    node->is_leaf = true;
    node->pred = label_sum * 2 >= input_sub->rows / 2 ? 1.0f : 0.0f;
    return;
  }

  uint32_t split_col = max_information_gain_col(input_sub, feature_set);
  feature_set[split_col] = false;
  float *col = mat_get_col(input_sub, split_col);
  float th = median(col, input_sub->rows);
  node->value = th;
  node->col = split_col;

  // NOTE: refactor
  Matrix *left_sub =
      mat_subselect(input_sub, (Select_Args){.filter_col = split_col,
                                             .threshold = th,
                                             .type = SELECT_LTE});
  Matrix *right_sub =
      mat_subselect(input_sub, (Select_Args){.filter_col = split_col,
                                             .threshold = th,
                                             .type = SELECT_GT});

  Node *left_child = malloc(sizeof(Node));
  left_child->left = NULL;
  left_child->right = NULL;
  left_child->is_leaf = false;
  // TODO: should this be the left child's label_sum?
  left_child->pred = label_sum * 2 >= input_sub->rows / 2 ? 1.0f : 0.0f;

  node->left = (struct Node *)left_child;
  node_split_binary(left_child, left_sub, feature_set, depth_l - 1);

  Node *right_child = malloc(sizeof(Node));
  right_child->left = NULL;
  right_child->right = NULL;
  right_child->is_leaf = false;
  // TODO: should this be the right child's label_sum?
  right_child->pred = label_sum * 2 >= input_sub->rows / 2 ? 1.0f : 0.0f;

  node->right = (struct Node *)right_child;
  node_split_binary(right_child, right_sub, feature_set, depth_l - 1);
  feature_set[split_col] = true;
}

float mse(float *y, float y_mean, uint32_t n_t) {
  float err = 0;
  for (uint32_t i = 0; i < n_t; i++) {
    err += pow((y[i] - y_mean), 2);
  }
  return err / n_t;
}

// returns -1 if mse is zero for all
int max_variance_reduction(Matrix *dataset, bool *feature_set) {
  float *l2_dists = malloc(sizeof(float) * dataset->cols);
  for (uint32_t i = 0; i < dataset->cols; i++)
    l2_dists[i] = -INFINITY;

  float *labels = mat_get_col(dataset, dataset->cols - 1);
  float label_mean = mean(labels, dataset->rows);
  float base_dist = mse(labels, label_mean, dataset->rows);

  // TODO: check this edge
  if (fabs(base_dist) < EPSILON)
    return -1;

  for (uint32_t i = 0; i < dataset->cols - 1; i++) {
    if (feature_set[i]) {
      float *col = mat_get_col(dataset, i);
      float th = median(col, dataset->rows);

      Matrix *left_sub = mat_subselect(
          dataset,
          (Select_Args){.filter_col = i, .threshold = th, .type = SELECT_LTE});
      Matrix *right_sub = mat_subselect(
          dataset,
          (Select_Args){.filter_col = i, .threshold = th, .type = SELECT_GT});

      float w_left = (float)left_sub->rows / dataset->rows;
      float w_right = (float)right_sub->rows / dataset->rows;

      float *labels_left = mat_get_col(left_sub, left_sub->cols - 1);
      float label_mean_left = mean(labels_left, left_sub->rows);
      float left_dist = mse(labels_left, label_mean_left, left_sub->rows);

      float *labels_right = mat_get_col(right_sub, right_sub->cols - 1);
      float label_mean_right = mean(labels_right, right_sub->rows);
      float right_dist = mse(labels_right, label_mean_right, right_sub->rows);

      l2_dists[i] = base_dist - left_dist * w_left - right_dist * w_right;
    }
  }

  float max_gain = l2_dists[0];
  uint32_t max_idx = 0;
  for (uint32_t i = 1; i < dataset->cols - 1; i++) {
    if (l2_dists[i] > max_gain) {
      max_gain = l2_dists[i];
      max_idx = i;
    }
  }

  return max_idx;
}

bool has_ident_features(Matrix *dataset, bool *feature_set) {
  float min_val = 0;
  float max_val = 0;
  for (uint32_t i = 0; i < dataset->cols; i++) {
    if (feature_set[i]) {
      float *col = mat_get_col(dataset, i);
      if (col[i] < min_val)
        min_val = col[i];
      if (col[i] > max_val)
        max_val = col[i];
    }
    if (fabsf(max_val - min_val) > EPSILON) {
      return false;
    }
  }
  return true;
}

// NOTE: as hyperparameters for the model struct
// min_samples_split
// min_samples_leaf
// min_impurity_decrease
void node_split_regression(Node *node, Matrix *input_sub, bool *feature_set,
                           uint32_t depth_l) {
  if (input_sub->rows == 0) {
    node->is_leaf = true;
    return;
  }

  int min_var_idx = max_variance_reduction(input_sub, feature_set);
  float pred =
      mean(mat_get_col(input_sub, input_sub->cols - 1), input_sub->rows);

  if (min_var_idx < 0) {
    node->is_leaf = true;
    node->pred = pred;
    return;
  }

  if (has_ident_features(input_sub, feature_set)) {
    node->is_leaf = true;
    node->pred = pred;
    return;
  }

  if (depth_l == 0) {
    node->is_leaf = true;
    node->pred = pred;
    return;
  }

  // No more attributes to be selected
  bool *attr = feature_set;
  uint32_t j = 0;
  while (!attr[j] && j < input_sub->cols - 1)
    j++;
  if (j >= input_sub->cols - 1) {
    node->is_leaf = true;
    node->pred = pred;
    return;
  }

  feature_set[min_var_idx] = false;
  float *col = mat_get_col(input_sub, min_var_idx);
  float th = median(col, input_sub->rows);
  node->value = th;
  node->col = min_var_idx;

  Matrix *left_sub =
      mat_subselect(input_sub, (Select_Args){.filter_col = min_var_idx,
                                             .threshold = th,
                                             .type = SELECT_LTE});
  Matrix *right_sub =
      mat_subselect(input_sub, (Select_Args){.filter_col = min_var_idx,
                                             .threshold = th,
                                             .type = SELECT_GT});

  Node *left_child = malloc(sizeof(Node));
  left_child->left = NULL;
  left_child->right = NULL;
  left_child->is_leaf = false;
  left_child->pred = pred;

  node->left = (struct Node *)left_child;
  node_split_regression(left_child, left_sub, feature_set, depth_l - 1);

  Node *right_child = malloc(sizeof(Node));
  right_child->left = NULL;
  right_child->right = NULL;
  right_child->is_leaf = false;
  right_child->pred = pred;

  node->right = (struct Node *)right_child;
  node_split_regression(right_child, right_sub, feature_set, depth_l - 1);
  feature_set[min_var_idx] = true;
}

void model_train(Model *model, Matrix *input, Matrix *labels) {
  assert(input->rows == labels->rows);
  assert(labels->cols == 1);

  bool *feature_set = malloc(sizeof(bool) * input->cols);
  memset(feature_set, true, sizeof(bool) * input->cols);
  Matrix *stacked = mat_hstack(input, labels);

  // switch
  if (model->is_regr)
    node_split_regression(model->root, stacked, feature_set, model->max_depth);
  else
    node_split_binary(model->root, stacked, feature_set, model->max_depth);
}

float _model_tree_traverse(Node *node, Matrix *input) {
  // assert
  if (node->is_leaf)
    return node->pred;
  return mat_get(input, 0, node->col) <= node->value
             ? _model_tree_traverse((Node *)node->left, input)
             : _model_tree_traverse((Node *)node->right, input);
}

float model_predict(Model *model, Matrix *input) {
  // assert input feature N against the trained model
  return _model_tree_traverse(model->root, input);
}

// Arbitrary score out of true label N
// not real accuracy -> score
float _node_prediction_accuracy(Node *node, Matrix *input, Matrix *labels) {
  double pred_score = 0.0;
  for (uint32_t row = 0; row < input->rows; row++)
    // NOTE: abstract?
    pred_score +=
        fabsf(_model_tree_traverse(node, mat_get_row_full(input, row)) -
              mat_get(labels, row, 0));
  return (float)pred_score;
}

float _node_mse(Node *node, Matrix *input, Matrix *labels) {
  // assert
  double total_mse = 0.0;
  for (uint32_t row = 0; row < input->rows; row++)
    // NOTE: abstract -> essentially MSE
    total_mse +=
        powf(mat_get(labels, row, 0) -
                 _model_tree_traverse(node, mat_get_row_full(input, row)),
             2);
  return (float)total_mse / input->rows;
}

float model_mse(Model *model, Matrix *input, Matrix *labels) {
  // assert input feature N against the trained model
  return _node_mse(model->root, input, labels);
}

float model_prediction_accuracy(Model *model, Matrix *input, Matrix *labels) {
  // assert input feature N against the trained model
  return _node_prediction_accuracy((Node *)model->root, input, labels);
}

void _reduced_error_prune(Node *node, Matrix *input, Matrix *labels,
                          bool is_regr) {
  if (node->is_leaf)
    return;

  // NOTE: quite inefficient

  Matrix *full_data = mat_hstack(input, labels);
  Matrix *left_sub =
      mat_subselect(full_data, (Select_Args){.filter_col = node->col,
                                             .threshold = node->value,
                                             .type = SELECT_LTE});
  Matrix *right_sub =
      mat_subselect(full_data, (Select_Args){.filter_col = node->col,
                                             .threshold = node->value,
                                             .type = SELECT_GT});

  MatrixTuple left_full = mat_hsplit(left_sub, input->cols);
  _reduced_error_prune((Node *)node->left, left_full.base, left_full.ext,
                       is_regr);
  MatrixTuple right_full = mat_hsplit(right_sub, input->cols);
  _reduced_error_prune((Node *)node->right, right_full.base, right_full.base,
                       is_regr);

  // temp
  float score_bef = !is_regr ? _node_prediction_accuracy(node, input, labels)
                             : -1.0 * _node_mse(node, input, labels);

  Node *left = (Node *)node->left;
  Node *right = (Node *)node->right;

  // make_leaf
  node->right = NULL;
  node->left = NULL;
  node->is_leaf = true;

  float score_aft = !is_regr ? _node_prediction_accuracy(node, input, labels)
                             : -1.0 * _node_mse(node, input, labels);

  if (score_aft < score_bef) {
    node->left = (struct Node *)left;
    node->right = (struct Node *)right;
    node->is_leaf = false;
  }
}

void model_prune(Model *model, Matrix *input, Matrix *labels) {
  // assert input feature N against the trained model
  return _reduced_error_prune(model->root, input, labels, model->is_regr);
}

// parse flags -> bin?
// bound checks for set lengths

Matrix *mat_create(Arena *a, uint32_t rows, uint32_t cols) {
  Matrix *mat = arena_alloc(a, sizeof(Matrix));
  mat->data = arena_alloc(a, rows * cols * sizeof(float));
  mat->rows = rows;
  mat->cols = cols;
  return mat;
}

Matrix *mat_create_from(Arena *a, uint32_t rows, uint32_t cols, float *data) {
  Matrix *mat = arena_alloc(a, sizeof(Matrix));
  mat->data = data;
  mat->rows = rows;
  mat->cols = cols;
  return mat;
}

// todo
Matrix *mat_load_from(Arena *a, uint32_t rows, uint32_t cols, FILE *fp);

Node *node_create(Arena *a, Node *left, Node *right, bool is_leaf, float pred,
                  float value, uint32_t col) {
  Node *node = arena_alloc(a, sizeof(Node));
  node->left = (struct Node *)left;
  node->right = (struct Node *)right;
  node->is_leaf = is_leaf;
  node->pred = pred;
  node->value = value;
  node->col = col;
  return node;
}

Node *node_create_default(Arena *a) {
  Node *node = arena_alloc(a, sizeof(Node));
  node->left = NULL;
  node->right = NULL;
  node->is_leaf = false;
  return node;
}

int main(int argc, char **argv) {
  FILE *fp;
  Arena a = {0};

  float *data_buf_train = arena_alloc(
      &a, sizeof(float) * FEATURE_DIM * (ROWS - HOLDOUT_LENGTH - PRUNE_LENGTH));
  float *label_buf_train =
      arena_alloc(&a, sizeof(float) * (ROWS - HOLDOUT_LENGTH - PRUNE_LENGTH));

  float *data_buf_valid =
      arena_alloc(&a, sizeof(float) * FEATURE_DIM * PRUNE_LENGTH);
  float *label_buf_valid = arena_alloc(&a, sizeof(float) * PRUNE_LENGTH);

  float *data_buf_test =
      arena_alloc(&a, sizeof(float) * FEATURE_DIM * HOLDOUT_LENGTH);
  float *label_buf_test = arena_alloc(&a, sizeof(float) * HOLDOUT_LENGTH);

  fp = fopen("features.mat", "rb");
  if (!fp) {
    perror("fopen");
    return EXIT_FAILURE;
  }

  size_t n = fread(data_buf_train, sizeof(float),
                   FEATURE_DIM * (ROWS - HOLDOUT_LENGTH - PRUNE_LENGTH), fp);
  if (n != FEATURE_DIM * (ROWS - HOLDOUT_LENGTH - PRUNE_LENGTH)) {
    return 1;
  }

  n = fread(data_buf_valid, sizeof(float), FEATURE_DIM * PRUNE_LENGTH, fp);
  if (n != FEATURE_DIM * PRUNE_LENGTH) {
    return 1;
  }

  n = fread(data_buf_test, sizeof(float), FEATURE_DIM * HOLDOUT_LENGTH, fp);
  if (n != FEATURE_DIM * HOLDOUT_LENGTH) {
    return 1;
  }

  fp = fopen("labels.mat", "rb");
  if (!fp) {
    perror("fopen");
    return EXIT_FAILURE;
  }

  if (fread(label_buf_train, sizeof(float),
            ROWS - HOLDOUT_LENGTH - PRUNE_LENGTH,
            fp) != ROWS - HOLDOUT_LENGTH - PRUNE_LENGTH ||
      fread(label_buf_valid, sizeof(float), PRUNE_LENGTH, fp) != PRUNE_LENGTH ||
      fread(label_buf_test, sizeof(float), HOLDOUT_LENGTH, fp) !=
          HOLDOUT_LENGTH)
    return 1;

  // Arena
  Matrix train_X = {
      .data = data_buf_train,
      .cols = FEATURE_DIM,
      .rows = ROWS - HOLDOUT_LENGTH - PRUNE_LENGTH,
  };
  Matrix train_y = {
      .data = label_buf_train,
      .cols = 1,
      .rows = ROWS - HOLDOUT_LENGTH - PRUNE_LENGTH,
  };

  Matrix valid_X = {
      .data = data_buf_valid,
      .cols = FEATURE_DIM,
      .rows = PRUNE_LENGTH,
  };
  Matrix valid_y = {
      .data = label_buf_valid,
      .cols = 1,
      .rows = PRUNE_LENGTH,
  };

  Matrix test_X = {
      .data = data_buf_test,
      .cols = FEATURE_DIM,
      .rows = HOLDOUT_LENGTH,
  };
  Matrix test_y = {
      .data = label_buf_test,
      .cols = 1,
      .rows = HOLDOUT_LENGTH,
  };

  // Arena
  Matrix bin_train_X = {.rows = DEFAULT_BINS,
                        .cols = train_X.cols,
                        .data =
                            malloc(sizeof(float) * FEATURE_DIM * DEFAULT_BINS)};
  bin_map_c(&bin_train_X, &train_X);

  Matrix bin_train_y = {.rows = DEFAULT_BINS,
                        .cols = train_y.cols,
                        .data = malloc(sizeof(float) * DEFAULT_BINS)};
  bin_map_c(&bin_train_y, &train_y);

  Node *root = node_create_default(&a);
  Model model = {.max_depth = DEFAULT_MAX_DEPTH,
                 .root = root,
                 .max_leaf_count = 0,
                 .is_regr = true};
  model_train(&model, &bin_train_X, &bin_train_y);

  for (uint32_t row = 0; row < HOLDOUT_LENGTH; row++) {
    printf("Pred: %f, true: %f\n",
           model_predict(&model, mat_get_row_full(&test_X, row)),
           mat_get(&test_y, row, 0));
  }

  printf("Before score: %f\n", model_mse(&model, &test_X, &test_y));
  model_prune(&model, &valid_X, &valid_y);
  printf("After score: %f\n", model_mse(&model, &test_X, &test_y));

  fclose(fp);
  arena_reset(&a);
  arena_free(&a);

  return 0;
}
