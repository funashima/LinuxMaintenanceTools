{-# LANGUAGE OverloadedStrings #-}

module Main where

import qualified Data.Text as T

import System.Exit (exitFailure, exitSuccess)

import Pacifica.AptParser
  ( parseAptList
  , parseAutoremoveCandidates
  )
import Pacifica.Types
  ( PackageEntry(..)
  , PackageName(..)
  , VersionDiff(..)
  )
import Pacifica.Version
  ( semverTriple
  , versionDiffLevel
  )

main :: IO ()
main = do
  assertEqual "semverTriple strips epoch and revision"
    (1, 2, 3)
    (semverTriple "2:1.2.3-4ubuntu5")

  assertEqual "major diff"
    Major
    (versionDiffLevel "1.9.9" "2.0.0")

  assertEqual "minor diff"
    Minor
    (versionDiffLevel "1.2.9" "1.3.0")

  assertEqual "patch diff"
    Patch
    (versionDiffLevel "1.2.3" "1.2.4")

  assertEqual "revision diff"
    Revision
    (versionDiffLevel "6.8.0-58.60" "6.8.0-59.61")

  let aptLine =
        "firefox/noble-updates 125.0+build1-0ubuntu0.24.04.1 amd64 [upgradable from: 124.0+build1-0ubuntu0.24.04.1]"
      parsed = parseAptList aptLine

  assertEqual "parseAptList length"
    1
    (length parsed)

  case parsed of
    [entry] -> do
      assertEqual "package name" (PackageName "firefox") (pkgName entry)
      assertEqual "origin" "noble-updates" (pkgOrigin entry)
      assertEqual "arch" "amd64" (pkgArch entry)
      assertEqual "selected by default" True (pkgSelected entry)
    _ -> failNow "expected exactly one parsed apt entry"

  let autoremoveText = T.unlines
        [ "Reading package lists... Done"
        , "The following packages will be REMOVED:"
        , "  old-kernel foo-lib"
        , "  unused-pkg"
        , "0 upgraded, 0 newly installed, 3 to remove and 0 not upgraded."
        ]

  assertEqual "parse autoremove candidates"
    [PackageName "foo-lib", PackageName "old-kernel", PackageName "unused-pkg"]
    (parseAutoremoveCandidates autoremoveText)

  putStrLn "All Pacifica parser/version tests passed."
  exitSuccess

assertEqual :: (Eq a, Show a) => String -> a -> a -> IO ()
assertEqual label expected actual =
  if expected == actual
    then pure ()
    else do
      putStrLn $ "FAILED: " <> label
      putStrLn $ "expected: " <> show expected
      putStrLn $ "actual:   " <> show actual
      exitFailure

failNow :: String -> IO a
failNow msg = do
  putStrLn $ "FAILED: " <> msg
  exitFailure
