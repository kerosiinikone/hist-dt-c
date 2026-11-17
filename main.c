#include <assert.h>
#include <linux/limits.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FEATURE_DIM 784
#define ROWS 1000
#define DEFAULT_BINS 255

// Decision tree (constant piecewise, classification)
//	-> tree building
//		-> finding entropy
//		-> partitioning
// Gradient boosting trees

// X -> n * m
// y -> n * 1
typedef struct {
  uint32_t rows, cols;
  // Accessing -> (i, j) (row-major)
  // (i) -> rows * i, (j) -> j
  // (i, j) -> rows * i + j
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
  // TODO: helper for matrix creation
  Matrix *stacked_mat = (Matrix *)malloc(sizeof(Matrix));
  stacked_mat->cols = base->cols + ext->cols;
  stacked_mat->rows = base->rows;
  stacked_mat->data =
      malloc(sizeof(float) * stacked_mat->cols * stacked_mat->rows);

  // By memcpy?
  for (uint32_t row = 0; row < stacked_mat->rows; row++)
    for (uint32_t col = 0; col < stacked_mat->cols; col++) {
      float val = row < base->rows ? mat_get(base, row, col)
                                   : mat_get(ext, row, col % base->cols);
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

// TODO: indices for labels?
typedef struct {
  // Might be unnecessary
  // bool *feature_set;
  // Index of the filter column
  uint32_t filter_col;
  // Numerical features only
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

// Arg order, data types
// Simplify the edge cases
// Forward declare
void bin_map(Matrix *bm, Matrix *input) {
  uint32_t bins = bm->rows;
  assert(bins != 0);

  size_t row = 0;
  size_t n_in = 0;
  float ratio = (float)input->rows / bins;
  double *sum_w = malloc(sizeof(double) * input->cols);
  for (; row < input->rows; row++) {
    for (size_t col = 0; col < input->cols; col++) {
      size_t nth_bin = (size_t)(row / ratio);
      if (nth_bin % bins == 0 && nth_bin != 0 && row != 0) {
        mat_set(bm, (uint32_t)(row / ratio - 1), col, sum_w[col] / ratio);
        sum_w[col] = 0;
        n_in = 0;
      }
      sum_w[col] += mat_get(input, row, col);
    }
    n_in++;
  }

  for (size_t col = 0; col < input->cols; col++) {
    assert(n_in != 0);
    mat_set(bm, (uint32_t)(row / ratio - 1), col, sum_w[col] / (double)n_in);
  }

  free(sum_w);
}

typedef struct {
  bool is_leaf;
  // Depending on if this is a leaf node,
  // the value is either the splitting
  // threshold or the constant prediction
  float value;
  uint32_t col;

  struct Node *left, *right;
} Node;

// See Algorithm 1: Histogram-based Algorithm
typedef struct {
  uint32_t max_depth;

  Node *root;
} Model;

// Rename -> for binary classification
// https://en.wikipedia.org/wiki/ID3_algorithm#Entropy
// Entropy of the last col, the label -> assumes a subselection is made
float entropy_calc_binary(Matrix *dataset) {
  double entropy = 0.0;
  uint32_t ones = 0;
  uint32_t zeros = 0;

  for (uint32_t row = 0; row < dataset->rows; row++) {
    // Allow for small floating point error
    if (fabsf(mat_get(dataset, row, dataset->cols - 1)) < 1e-12) {
      zeros++;
    } else {
      // All other non-zero labels turn to binary one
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

// NOTE: Requires a resplit and recalc median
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

  uint32_t max = inf_gains[0];
  for (uint32_t i = 1; i < dataset->cols; i++) {
    if (inf_gains[i] > max) {
      max = inf_gains[i];
    }
  }

  return max;
}

// Feature set in backtracking -> double pointer or not?
void node_split(Node *node, Matrix *input_sub, bool **feature_set,
                uint32_t depth_l) {
  // Check edge condition
  //
  // Calculate information gain for each column -> get values by column
  //
  // Find the highest -> get the median value
  // https://stackoverflow.com/questions/1961173/median-function-in-c-math-library
  //
  // Perform split
  // split into two nodes (with LT and GT subselections)
}

// ID3 with backtracking -> O2 example
// Binning done beforehand -> tree-builder is agnostic to
// the feature discretization
void model_train(Model *model, Matrix *input_bin, Matrix *labels_bin) {
  assert(input_bin->rows == labels_bin->rows);
  assert(labels_bin->cols == 1);

  // Start with a full set of features
  bool *feature_set = malloc(sizeof(bool) * input_bin->cols);
  memset(feature_set, true, sizeof(bool) * input_bin->cols);
  // TODO: hstack data and labels -> helper
  // node_split(model->root);
}

// Not permutation invariant
int main() {
  FILE *fp;
  // Arena
  float *float_buf = malloc(sizeof(float) * FEATURE_DIM * ROWS);

  fp = fopen("features.mat", "rb");
  if (!fp) {
    perror("fopen");
    return EXIT_FAILURE;
  }
  size_t ret = fread(float_buf, sizeof(float), FEATURE_DIM * ROWS, fp);

  // Arena
  Matrix input_data = {
      .data = float_buf,
      .cols = FEATURE_DIM,
      .rows = ROWS,
  };

  // Arena
  Matrix bin_mapped = {.rows = DEFAULT_BINS,
                       .cols = input_data.cols,
                       .data =
                           malloc(sizeof(float) * FEATURE_DIM * DEFAULT_BINS)};

  bin_map(&bin_mapped, &input_data);

  // {
  //   float test_data[4] = {0.2, 0.1, 0.4, 1.9};
  //   Matrix test_input = {
  //       .data = test_data,
  //       .cols = 2,
  //       .rows = 2,
  //   };
  //   Matrix binned_test = {
  //       .rows = 1, .cols = test_input.cols, .data = malloc(sizeof(float) *
  //       2)};
  //   bin_map(&binned_test, &test_input);
  //
  //   for (size_t i = 0; i < 2; i++) {
  //     printf("%f ", binned_test.data[i]);
  //   }
  // }

  fclose(fp);
  return 0;
}
