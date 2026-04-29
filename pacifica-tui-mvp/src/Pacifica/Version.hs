{-# LANGUAGE OverloadedStrings #-}

module Pacifica.Version
  ( versionDiffLevel
  , semverTriple
  ) where

import qualified Data.Text as T

import Data.Char (isDigit)
import Data.Maybe (mapMaybe)
import Data.Text (Text)
import Text.Read (readMaybe)

import Pacifica.Types (VersionDiff(..))

versionDiffLevel :: Text -> Text -> VersionDiff
versionDiffLevel current candidate
  | current == candidate = Same
  | a0 /= b0 = Major
  | a1 /= b1 = Minor
  | a2 /= b2 = Patch
  | otherwise = Revision
  where
    (a0, a1, a2) = semverTriple current
    (b0, b1, b2) = semverTriple candidate

semverTriple :: Text -> (Int, Int, Int)
semverTriple ver =
  case take 3 (numbersOnly (stripDebianRevision (stripEpoch ver)) ++ repeat 0) of
    [x, y, z] -> (x, y, z)
    _ -> (0, 0, 0)
  where
    stripEpoch t =
      case T.breakOn ":" t of
        (_, "") -> t
        (_, rest) -> T.drop 1 rest

    stripDebianRevision =
      T.takeWhile (/= '-')

numbersOnly :: Text -> [Int]
numbersOnly t =
  mapMaybe (readMaybe . T.unpack) $
    filter (T.all isDigit) $
      T.groupBy (\a b -> isDigit a == isDigit b) t
