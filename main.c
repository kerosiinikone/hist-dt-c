#include <assert.h>
#include <linux/limits.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FEATURE_DIM 60
#define ROWS 207
#define DEFAULT_BINS 20
#define DEFAULT_MAX_DEPTH 2
#define HOLDOUT_LENGTH 15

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
  for (uint32_t col = 0; col < input->cols; col++) {
    mat_set(row_mat, 0, col, mat_get(input, row, col));
  }
  return row_mat;
}

float *mat_get_col(Matrix *input, uint32_t col) {
  assert(col < input->cols);
  // Arena allocate
  float *col_vals = malloc(sizeof(float) * input->rows);
  for (uint32_t row = 0; row < input->rows; row++) {
    col_vals[0] = mat_get(input, row, col);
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

// Uses arena allocation implicitly
Matrix *mat_subselect(Matrix *input, Select_Args args) {
  assert(args.filter_col < input->cols);

  uint32_t cols = input->cols;
  uint32_t rows = input->rows;
  uint32_t offset = 0;
  uint32_t n_rows = 0;

  // Assume all selected -> full matrix
  float *copied = malloc(sizeof(float) * cols * rows);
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

typedef struct {
  uint32_t max_depth;
  // Must be set!
  // uint32_t features;
  Node *root;
} Model;

// Rename -> for binary classification
// https://en.wikipedia.org/wiki/ID3_algorithm#Entropy
// Entropy of the last col, the label -> assumes a subselection is made
// _entropy for multiclass, generic?
float entropy_calc_binary(Matrix *dataset) {
  double entropy = 0.0f;
  uint32_t ones = 0, zeros = 0;

  for (uint32_t row = 0; row < dataset->rows; row++) {
    // Allow for small floating point error
    if (fabsf(mat_get(dataset, row, dataset->cols - 1)) < 1e-12) {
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

uint32_t max_information_gain_col(Matrix *dataset, bool *feature_set) {
  float *inf_gains = malloc(sizeof(float) * dataset->cols);
  float base_entropy = entropy_calc_binary(dataset);

  for (uint32_t i = 0; i < dataset->cols; i++) {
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
  for (uint32_t i = 1; i < dataset->cols; i++) {
    if (inf_gains[i] > max) {
      max = inf_gains[i];
      max_idx = i;
    }
  }

  return max_idx;
}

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
  left_child->col = split_col;
  left_child->is_leaf = false;
  left_child->pred = label_sum * 2 >= input_sub->rows / 2 ? 1.0f : 0.0f;

  node->left = (struct Node *)left_child;
  node_split_binary(left_child, left_sub, feature_set, depth_l - 1);

  Node *right_child = malloc(sizeof(Node));
  right_child->left = NULL;
  right_child->right = NULL;
  right_child->col = split_col;
  right_child->is_leaf = false;
  right_child->pred = label_sum * 2 >= input_sub->rows / 2 ? 1.0f : 0.0f;

  node->right = (struct Node *)right_child;
  node_split_binary(right_child, right_sub, feature_set, depth_l - 1);
  feature_set[split_col] = true;
}

// Binning done beforehand -> tree-builder is agnostic to
// the feature discretization
void model_train(Model *model, Matrix *input, Matrix *labels) {
  assert(input->rows == labels->rows);
  assert(labels->cols == 1);

  bool *feature_set = malloc(sizeof(bool) * input->cols);
  memset(feature_set, true, sizeof(bool) * input->cols);
  Matrix *stacked = mat_hstack(input, labels);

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

// TODO: parse flags -> bin?
int main() {
  FILE *fp;
  // Arena
  float *data_buf_train =
      malloc(sizeof(float) * FEATURE_DIM * (ROWS - HOLDOUT_LENGTH));
  float *label_buf_train = malloc(sizeof(float) * (ROWS - HOLDOUT_LENGTH));

  float *data_buf_test = malloc(sizeof(float) * FEATURE_DIM * HOLDOUT_LENGTH);
  float *label_buf_test = malloc(sizeof(float) * HOLDOUT_LENGTH);

  fp = fopen("features.mat", "rb");
  if (!fp) {
    perror("fopen");
    return EXIT_FAILURE;
  }
  if (fread(data_buf_train, sizeof(float),
            FEATURE_DIM * (ROWS - HOLDOUT_LENGTH),
            fp) != FEATURE_DIM * (ROWS - HOLDOUT_LENGTH) ||
      fread(data_buf_test, sizeof(float), FEATURE_DIM * HOLDOUT_LENGTH, fp) !=
          FEATURE_DIM * HOLDOUT_LENGTH)
    return 1;

  fp = fopen("labels.mat", "rb");
  if (!fp) {
    perror("fopen");
    return EXIT_FAILURE;
  }
  if (fread(label_buf_train, sizeof(float), ROWS - HOLDOUT_LENGTH, fp) !=
          ROWS - HOLDOUT_LENGTH ||
      fread(label_buf_test, sizeof(float), HOLDOUT_LENGTH, fp) !=
          HOLDOUT_LENGTH)
    return 1;

  // Arena
  Matrix train_X = {
      .data = data_buf_train,
      .cols = FEATURE_DIM,
      .rows = ROWS - HOLDOUT_LENGTH,
  };
  // Transpose?
  Matrix train_y = {
      .data = label_buf_train,
      .cols = 1,
      .rows = ROWS - HOLDOUT_LENGTH,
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
  bin_map_d(&bin_train_y, &train_y);

  Node *root = malloc(sizeof(Node));
  root->left = NULL;
  root->right = NULL;
  root->col = 0;
  root->is_leaf = false;

  Model model = {.max_depth = DEFAULT_MAX_DEPTH, .root = root};
  model_train(&model, &bin_train_X, &bin_train_y);

  // LOO validation would be cool
  uint32_t diff_sum = 0;
  for (uint32_t row = 0; row < HOLDOUT_LENGTH; row++) {
    float y_true = test_y.data[row];
    // printf("y_true: %f", y_true);
    diff_sum +=
        fabsf(model_predict(&model, mat_get_row_full(&test_X, row)) - y_true);
  }
  printf("Total diff: %d", diff_sum);

  fclose(fp);
  return 0;
}
