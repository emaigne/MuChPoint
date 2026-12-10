#include <Rcpp.h>
#include <cmath>
#include <iostream>

using namespace Rcpp;
using namespace std;

//' Compute the Delta of the dynamic programming
//'
//' Compute the Delta of the dynamic programming in \code{\link{Rcpp}}
//'
//' @param x the matrix of rank
//' @export Compute_Cn1n2
//' @rdname Compute_Cn1n2
// [[Rcpp::export]]
NumericMatrix Compute_Cn1n2(NumericMatrix x) {

  int n = x.nrow();
  NumericMatrix mat(x.nrow(),x.ncol());
  NumericVector vect(x.ncol());
  NumericVector vect_bis(x.ncol());
  NumericVector vect_suite(x.ncol());

  // calcul du vecteur des sommes de colonnes dans le cas de la diagonale
  for(int ii=0;ii<n;ii++)
  { double sum =0;
    for(int jj=0;jj<n;jj++){
      sum = sum + std::pow(x(jj,ii)/(2*n+2),2);
      vect(ii) = sum;
    }}



  for(int n1 = 0; n1 < n; ++n1) {
    for(int n2 = 0; n2 < n; ++n2) {

      // cas de la diagonale
      if(n1==n2) { mat(n1,n2) = vect(n1); }

      // cas courant
      else if (n2>n1) {

        double res = 0;
        for(int i=0;i< n;i++)
        {
          double sum2 = 0;
          for(int j=n1;j<=n2;j++){
            sum2 = sum2 + x(i,j);
          }
          vect_bis(i) = sum2;
          vect_suite(i) = std::pow(vect_bis(i)/((n2+1)-n1)-(n+1)/2.0,2);
          res=res + vect_suite(i)*((n2+1)-n1);
        }
        mat(n1,n2) = res;

      }

      // reste de la matrice remplie de zero
      else {
        mat(n1,n2)=0;
      }
      Rcpp::checkUserInterrupt();
    }
  }
  return mat;
}


//' Compute the Delta of the dynamic programming (cumulative sums)
//'
//' Same result as \code{\link{Compute_Cn1n2}}, but in O(n^3) instead of
//' O(n^4): for a given \code{n1}, the row sums of \code{x[, n1:n2]} are updated
//' when \code{n2} increases instead of being recomputed from \code{n1}. The
//' additions are made in the same order as in \code{Compute_Cn1n2}, so the
//' result is identical, not only close.
//'
//' @param x the matrix of rank
//' @export Compute_Cn1n2_cumsum
//' @rdname Compute_Cn1n2_cumsum
// [[Rcpp::export]]
NumericMatrix Compute_Cn1n2_cumsum(NumericMatrix x) {

  int n = x.nrow();
  NumericMatrix mat(x.nrow(), x.ncol());   // filled with 0 (lower triangle stays 0)
  NumericVector rowsum(n);                 // rowsum(i) = sum_{j=n1}^{n2} x(i,j)

  // Diagonal: same formula as Compute_Cn1n2
  for (int ii = 0; ii < n; ii++) {
    double sum = 0;
    for (int jj = 0; jj < n; jj++) {
      sum = sum + std::pow(x(jj, ii) / (2 * n + 2), 2);
    }
    mat(ii, ii) = sum;
  }

  for (int n1 = 0; n1 < n; ++n1) {
    for (int i = 0; i < n; i++) {
      rowsum(i) = x(i, n1);
    }
    for (int n2 = n1 + 1; n2 < n; ++n2) {
      double len = (n2 + 1) - n1;
      double res = 0;
      for (int i = 0; i < n; i++) {
        rowsum(i) = rowsum(i) + x(i, n2);
        res = res + std::pow(rowsum(i) / len - (n + 1) / 2.0, 2) * len;
      }
      mat(n1, n2) = res;
    }
    Rcpp::checkUserInterrupt();
  }
  return mat;
}
